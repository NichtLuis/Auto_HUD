import CoreGraphics
import Foundation
import OnnxRuntimeBindings
import QuartzCore
import Vision

struct CarView {
    let id: Int
    let box: CGRect
    let lane: Int?
    let line: String?
    let conf: Float
}

struct HudFrame {
    let imgW: Int
    let imgH: Int
    let cars: [CarView]
    let lanes: [Int: CarView] // naechstes Auto pro Spur (-1, 0, 1)
    let fps: Float
    let detMs: Int
    let clipMs: Int
}

/// Die ganze Erkennung, wie die Pipeline in hud.py:
/// YOLO jedes Frame, CLIP und Texterkennung im Hintergrund, damit die Anzeige fluessig bleibt.
final class Engine {
    let db: CarDb
    private let env: ORTEnv
    private let detector: Detector
    private let clip: ClipClassifier
    private let tracker: Tracker
    private let clipQueue = DispatchQueue(label: "autohud.clip", qos: .userInitiated)
    private let ocrQueue = DispatchQueue(label: "autohud.ocr", qos: .utility)

    private let lock = NSLock()
    private var _clipBusy = false
    private var _ocrBusy = false
    private var _clipMs = 0

    var thr: Float = 0.2     // Mindest-Sicherheit fuer eine Modellanzeige
    var every = 4            // jedes Auto hoechstens alle N Frames neu klassifizieren
    var minPx: CGFloat = 70  // Mindestbreite eines Autos in Pixeln fuer CLIP
    private let minVotes = 2

    private var frameNo = 0
    private var lastT: CFTimeInterval = 0
    private var fps: Float = 0

    init() throws {
        let d = try CarDb()
        let e = try ORTEnv(loggingLevel: .warning)
        detector = try Detector(env: e, size: d.yoloSize)
        clip = try ClipClassifier(env: e, db: d)
        tracker = Tracker(nClasses: d.cars.count)
        db = d
        env = e
    }

    private func locked<T>(_ f: () -> T) -> T {
        lock.lock(); defer { lock.unlock() }
        return f()
    }

    func process(_ img: CGImage, params: LaneParams, zoom: CGFloat, useOcr: Bool) throws -> HudFrame {
        frameNo += 1
        let fn = frameNo
        let t0 = CACurrentMediaTime()
        let dets = try detector.detect(img)
        let detMs = Int((CACurrentMediaTime() - t0) * 1000)
        let tracks = tracker.update(dets, frame: fn)

        // CLIP: immer nur ein Auto gleichzeitig im Hintergrund, das groesste (naechste) zuerst
        if !locked({ _clipBusy }) {
            let t = tracks.filter { $0.box.width >= minPx && fn - $0.lastCls >= every }
                .max { $0.box.width < $1.box.width }
            if let t = t, let crop = cropBox(img, t.box, pad: 0.08) {
                t.lastCls = fn
                locked { _clipBusy = true }
                let weight = Float(min(t.box.width / 250, 1.5)) // nahe Autos zaehlen mehr
                clipQueue.async { [weak self] in
                    guard let self = self else { return }
                    let s = CACurrentMediaTime()
                    do {
                        let probs = try self.clip.classify(crop)
                        t.addVote(probs, weight: weight)
                    } catch {
                        NSLog("AutoHud CLIP-Fehler: \(error)")
                    }
                    let ms = Int((CACurrentMediaTime() - s) * 1000)
                    self.locked { self._clipMs = ms; self._clipBusy = false }
                }
            }
        }

        // Schriftzuege (RS6, M2, GTI ...) mit Apples Texterkennung lesen
        if useOcr && !locked({ _ocrBusy }) {
            let t = tracks.filter { $0.badge == nil && $0.box.width >= 140 && fn - $0.lastOcr >= every * 3 }
                .max { $0.box.width < $1.box.width }
            if let t = t, let crop = cropBox(img, t.box, topFraction: 0.25) {
                t.lastOcr = fn
                locked { _ocrBusy = true }
                ocrQueue.async { [weak self] in
                    guard let self = self else { return }
                    let text = Engine.readText(crop)
                    self.applyBadge(t, text)
                    self.locked { self._ocrBusy = false }
                }
            }
        }

        let p = params.forZoom(zoom)
        let views = tracks.map { t -> CarView in
            let (line, conf) = describe(t)
            return CarView(id: t.id, box: t.box, lane: Lanes.laneOf(t.box, w: img.width, h: img.height, p: p),
                           line: line, conf: conf)
        }
        var lanes: [Int: CarView] = [:]
        for v in views {
            guard let lane = v.lane else { continue }
            if let cur = lanes[lane], cur.box.maxY >= v.box.maxY { continue } // unterste Kante = am naechsten
            lanes[lane] = v
        }

        let now = CACurrentMediaTime()
        if lastT > 0 {
            let inst = Float(1 / (now - lastT))
            fps = fps == 0 ? inst : 0.9 * fps + 0.1 * inst
        }
        lastT = now
        return HudFrame(imgW: img.width, imgH: img.height, cars: views, lanes: lanes, fps: fps,
                        detMs: detMs, clipMs: locked { _clipMs })
    }

    private static func readText(_ img: CGImage) -> [String] {
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = .accurate
        req.usesLanguageCorrection = false
        let handler = VNImageRequestHandler(cgImage: img, options: [:])
        do {
            try handler.perform([req])
        } catch {
            return []
        }
        return (req.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    }

    private func describe(_ t: Track) -> (String?, Float) {
        let (idx, conf) = t.best(thr: thr, minVotes: minVotes)
        let car = idx.map { db.cars[$0] }
        // Schriftzug gewinnt, ausser CLIP kennt schon genau dieses Modell ("M2 G87" ist genauer als "M2")
        if let b = t.badge, !(car != nil && car!.model.uppercased() == b.badge) { return (b.line, conf) }
        if let car = car { return (car.line, conf) }
        return (nil, conf)
    }

    private func applyBadge(_ t: Track, _ lines: [String]) {
        let (idx, _) = t.best(thr: thr, minVotes: minVotes)
        let make = idx.map { db.cars[$0].make }
        for line in lines {
            let up = line.uppercased()
            let parts = up.split(whereSeparator: { $0 == " " || $0 == "-" }).map(String.init)
            let candidates = [up.replacingOccurrences(of: " ", with: "")] + parts
            for c in candidates {
                let key = String(c.filter { $0.isLetter || $0.isNumber })
                guard let b = db.badges[key] else { continue }
                // nur uebernehmen, wenn die Marke passt (schuetzt vor Kennzeichen-Fehllesungen)
                if make == nil || b.make.lowercased() == make!.lowercased() {
                    t.badge = b
                    return
                }
            }
        }
    }
}
