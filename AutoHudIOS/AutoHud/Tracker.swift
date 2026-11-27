import CoreGraphics
import Foundation

/// Merkt sich pro Auto die gesammelten Ergebnisse ueber mehrere Frames.
final class Track {
    let id: Int
    var box: CGRect
    var lastCls: Int = -1000
    var lastOcr: Int = -1000
    var lastSeen: Int = 0

    private let lock = NSLock()
    private var probSum: [Float]
    private var weight: Float = 0
    private var votes = 0
    private var _badge: Badge?

    init(id: Int, box: CGRect, nClasses: Int) {
        self.id = id
        self.box = box
        probSum = [Float](repeating: 0, count: nClasses)
    }

    var badge: Badge? {
        get { lock.lock(); defer { lock.unlock() }; return _badge }
        set { lock.lock(); _badge = newValue; lock.unlock() }
    }

    /// Index des wahrscheinlichsten Modells (oder nil, wenn zu unsicher) und die Sicherheit
    func best(thr: Float, minVotes: Int) -> (Int?, Float) {
        lock.lock(); defer { lock.unlock() }
        if votes < minVotes || weight <= 0 || probSum.isEmpty { return (nil, 0) }
        var bi = 0
        for i in probSum.indices where probSum[i] > probSum[bi] { bi = i }
        let c = probSum[bi] / weight
        return (c >= thr ? bi : nil, c)
    }

    func addVote(_ p: [Float], weight w: Float) {
        lock.lock(); defer { lock.unlock() }
        if p.count != probSum.count { return }
        for i in p.indices { probSum[i] += w * p[i] }
        weight += w
        votes += 1
    }
}

/// Einfaches Tracking: ordnet neue Boxen per Ueberlappung den bekannten Autos zu.
final class Tracker {
    private let nClasses: Int
    private var tracks: [Track] = []
    private var nextId = 1

    init(nClasses: Int) { self.nClasses = nClasses }

    func update(_ dets: [CGRect], frame: Int) -> [Track] {
        var pairs: [(CGFloat, Int, Int)] = [] // iou, track-index, det-index
        for (ti, t) in tracks.enumerated() {
            for (di, d) in dets.enumerated() {
                let v = iou(t.box, d)
                if v > 0.25 { pairs.append((v, ti, di)) }
            }
        }
        pairs.sort { $0.0 > $1.0 }
        var usedT = Set<Int>(), usedD = Set<Int>()
        for (_, ti, di) in pairs {
            if usedT.contains(ti) || usedD.contains(di) { continue }
            usedT.insert(ti)
            usedD.insert(di)
            tracks[ti].box = dets[di]
            tracks[ti].lastSeen = frame
        }
        for (di, d) in dets.enumerated() where !usedD.contains(di) {
            let t = Track(id: nextId, box: d, nClasses: nClasses)
            nextId += 1
            t.lastSeen = frame
            tracks.append(t)
        }
        tracks.removeAll { frame - $0.lastSeen > 10 }
        return tracks.filter { $0.lastSeen == frame }
    }
}
