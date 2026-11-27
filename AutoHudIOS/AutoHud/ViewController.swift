import AVFoundation
import UIKit
import VideoToolbox

/// Werte, die der Kamera-Thread pro Bild braucht (werden im UI-Thread geaendert).
private final class Shared {
    private let lock = NSLock()
    private var _engine: Engine?
    private var _params = LaneParams()
    private var _zoom: CGFloat = 1
    private var _ocr = true

    func set(engine: Engine? = nil, params: LaneParams? = nil, zoom: CGFloat? = nil, ocr: Bool? = nil) {
        lock.lock(); defer { lock.unlock() }
        if let e = engine { _engine = e }
        if let p = params { _params = p }
        if let z = zoom { _zoom = z }
        if let o = ocr { _ocr = o }
    }

    func snapshot() -> (Engine?, LaneParams, CGFloat, Bool) {
        lock.lock(); defer { lock.unlock() }
        return (_engine, _params, _zoom, _ocr)
    }
}

final class ViewController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let session = AVCaptureSession()
    private let videoQueue = DispatchQueue(label: "autohud.video", qos: .userInitiated)
    private var device: AVCaptureDevice?
    private let previewLayer = AVCaptureVideoPreviewLayer()
    private let overlay = OverlayView()
    private let panel = UIView()
    private let gear = UIButton(type: .system)
    private let shared = Shared()
    private let prefs = UserDefaults.standard

    private var params = LaneParams()
    private var zoomPref: CGFloat = 1

    override var prefersStatusBarHidden: Bool { true }
    override var prefersHomeIndicatorAutoHidden: Bool { true }
    override var preferredScreenEdgesDeferringSystemGestures: UIRectEdge { .all }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { .landscapeRight }

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black
        loadPrefs()
        buildUi()

        overlay.status = "Lade Modelle ..."
        overlay.setNeedsDisplay()
        // Modelle laden dauert ein paar Sekunden, deshalb nicht im UI-Thread
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                let e = try Engine()
                DispatchQueue.main.async {
                    guard let self = self else { return }
                    self.shared.set(engine: e)
                    self.overlay.status = nil
                    self.overlay.setNeedsDisplay()
                }
            } catch {
                NSLog("AutoHud Laden fehlgeschlagen: \(error)")
                DispatchQueue.main.async {
                    self?.overlay.status = "Fehler: \(error.localizedDescription)"
                    self?.overlay.setNeedsDisplay()
                }
            }
        }

        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startCamera()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in
                DispatchQueue.main.async {
                    if ok { self.startCamera() } else { self.noCamera() }
                }
            }
        default:
            noCamera()
        }
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer.frame = view.bounds
        overlay.frame = view.bounds
        let pw: CGFloat = 360
        let size = panel.systemLayoutSizeFitting(CGSize(width: pw, height: UIView.layoutFittingCompressedSize.height),
                                                 withHorizontalFittingPriority: .required,
                                                 verticalFittingPriority: .fittingSizeLevel)
        let ph = min(size.height, view.bounds.height - 20)
        let safe = view.safeAreaInsets
        panel.frame = CGRect(x: view.bounds.width - pw - safe.right - 8, y: (view.bounds.height - ph) / 2,
                             width: pw, height: ph)
        gear.frame = CGRect(x: view.bounds.width - 70 - safe.right, y: 4, width: 64, height: 50)
        overlay.setNeedsDisplay()
    }

    private func noCamera() {
        overlay.status = "Ohne Kamera-Berechtigung geht es nicht (Einstellungen > Auto-HUD)"
        overlay.setNeedsDisplay()
    }

    // ------------------------------------------------------------------ Oberflaeche

    private func buildUi() {
        previewLayer.session = session
        previewLayer.videoGravity = .resizeAspectFill
        view.layer.addSublayer(previewLayer)

        overlay.params = params
        overlay.hudMode = prefs.object(forKey: "hud") as? Bool ?? true
        // Tippen wechselt zwischen schwarzem HUD und Kamerabild
        overlay.addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(toggleHud)))
        view.addSubview(overlay)

        buildSettings()
        view.addSubview(panel)

        gear.setTitle("⚙", for: .normal)
        gear.titleLabel?.font = UIFont.systemFont(ofSize: 30)
        gear.setTitleColor(UIColor(red: 80 / 255, green: 1, blue: 80 / 255, alpha: 1), for: .normal)
        gear.addTarget(self, action: #selector(toggleSettings), for: .touchUpInside)
        view.addSubview(gear)
    }

    @objc private func toggleHud() {
        overlay.hudMode.toggle()
        prefs.set(overlay.hudMode, forKey: "hud")
        overlay.setNeedsDisplay()
    }

    @objc private func toggleSettings() {
        let open = panel.isHidden
        panel.isHidden = !open
        // beim Einstellen Kamerabild mit Hilfslinien zeigen
        overlay.showGuides = open
        if open { overlay.hudMode = false }
        overlay.setNeedsDisplay()
    }

    private func buildSettings() {
        panel.backgroundColor = UIColor(white: 20 / 255, alpha: 220 / 255)
        panel.layer.cornerRadius = 12
        panel.isHidden = true

        let stack = UIStackView()
        stack.axis = .vertical
        stack.spacing = 6
        stack.translatesAutoresizingMaskIntoConstraints = false
        panel.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: panel.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: panel.trailingAnchor, constant: -16),
            stack.topAnchor.constraint(equalTo: panel.topAnchor, constant: 12),
            stack.bottomAnchor.constraint(equalTo: panel.bottomAnchor, constant: -12),
        ])

        func header(_ t: String) {
            let l = UILabel()
            l.text = t
            l.numberOfLines = 0
            l.font = UIFont.systemFont(ofSize: 14)
            l.textColor = UIColor(red: 1, green: 200 / 255, blue: 0, alpha: 1)
            stack.addArrangedSubview(l)
        }

        func slider(_ label: String, _ lo: Float, _ hi: Float, _ value: CGFloat, _ set: @escaping (CGFloat) -> Void) {
            let l = UILabel()
            l.textColor = .white
            l.font = UIFont.systemFont(ofSize: 14)
            l.text = String(format: "%@: %.2f", label, Double(value))
            let s = UISlider()
            s.minimumValue = lo
            s.maximumValue = hi
            s.value = Float(value)
            s.addAction(UIAction { [weak self] _ in
                set(CGFloat(s.value))
                l.text = String(format: "%@: %.2f", label, Double(s.value))
                self?.settingsChanged()
            }, for: .valueChanged)
            stack.addArrangedSubview(l)
            stack.addArrangedSubview(s)
        }

        header("Spuren einstellen (gelbe Linien auf die echten Spuren legen)")
        slider("Horizont", 0.2, 0.8, params.horizon) { [weak self] in self?.params.horizon = $0 }
        slider("Spurbreite", 0.3, 1.6, params.laneWidth) { [weak self] in self?.params.laneWidth = $0 }
        slider("Spurmitte", 0.3, 0.7, params.laneCenter) { [weak self] in self?.params.laneCenter = $0 }
        header("Zoom fuer weiter entfernte Autos (Spuren werden automatisch umgerechnet)")
        slider("Zoom", 1, 8, zoomPref) { [weak self] in
            self?.zoomPref = $0
            self?.applyZoom()
        }

        let row = UIStackView()
        row.axis = .horizontal
        row.spacing = 10
        let l = UILabel()
        l.text = "Schriftzuege lesen (RS6, M2, GTI ...)"
        l.textColor = .white
        l.font = UIFont.systemFont(ofSize: 14)
        l.numberOfLines = 0
        let sw = UISwitch()
        sw.isOn = prefs.object(forKey: "ocr") as? Bool ?? true
        shared.set(ocr: sw.isOn)
        sw.addAction(UIAction { [weak self] _ in
            self?.shared.set(ocr: sw.isOn)
            self?.prefs.set(sw.isOn, forKey: "ocr")
        }, for: .valueChanged)
        row.addArrangedSubview(sw)
        row.addArrangedSubview(l)
        stack.addArrangedSubview(row)
    }

    private func settingsChanged() {
        savePrefs()
        shared.set(params: params)
        overlay.params = params
        overlay.setNeedsDisplay()
    }

    // ------------------------------------------------------------------ Kamera

    private func startCamera() {
        // Dual-Kamera (Weitwinkel + Tele) wechselt beim Zoomen von selbst aufs Teleobjektiv
        let discovery = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInDualCamera, .builtInWideAngleCamera],
                                                         mediaType: .video, position: .back)
        guard let dev = discovery.devices.first ?? AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: dev) else {
            overlay.status = "Keine Kamera gefunden"
            overlay.setNeedsDisplay()
            return
        }
        device = dev

        session.beginConfiguration()
        session.sessionPreset = session.canSetSessionPreset(.hd1280x720) ? .hd1280x720 : .high
        if session.canAddInput(input) { session.addInput(input) }

        let out = AVCaptureVideoDataOutput()
        out.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        // immer nur das neueste Bild verarbeiten, alte verwerfen (Echtzeit)
        out.alwaysDiscardsLateVideoFrames = true
        out.setSampleBufferDelegate(self, queue: videoQueue)
        if session.canAddOutput(out) { session.addOutput(out) }
        if let conn = out.connection(with: .video) { setLandscape(conn) }
        session.commitConfiguration()
        if let conn = previewLayer.connection { setLandscape(conn) }

        videoQueue.async { [weak self] in
            self?.session.startRunning()
            DispatchQueue.main.async { self?.applyZoom() }
        }
    }

    private func setLandscape(_ conn: AVCaptureConnection) {
        if #available(iOS 17.0, *) {
            if conn.isVideoRotationAngleSupported(0) { conn.videoRotationAngle = 0 }
        } else if conn.isVideoOrientationSupported {
            conn.videoOrientation = .landscapeRight
        }
    }

    /// Setzt den Zoom, begrenzt auf das, was die Kamera kann.
    private func applyZoom() {
        guard let dev = device else { return }
        let hi = min(8, dev.maxAvailableVideoZoomFactor)
        let z = min(max(zoomPref, dev.minAvailableVideoZoomFactor), hi)
        do {
            try dev.lockForConfiguration()
            dev.videoZoomFactor = z
            dev.unlockForConfiguration()
        } catch {
            NSLog("AutoHud Zoom-Fehler: \(error)")
        }
        shared.set(zoom: z)
        overlay.zoom = z
        overlay.setNeedsDisplay()
        savePrefs()
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let (engine, params, zoom, ocr) = shared.snapshot()
        guard let e = engine, let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var cg: CGImage?
        VTCreateCGImageFromCVPixelBuffer(pb, options: nil, imageOut: &cg)
        guard let img = cg else { return }
        do {
            let f = try e.process(img, params: params, zoom: zoom, useOcr: ocr)
            DispatchQueue.main.async { [weak self] in
                self?.overlay.frameData = f
                self?.overlay.setNeedsDisplay()
            }
        } catch {
            NSLog("AutoHud Verarbeitung fehlgeschlagen: \(error)")
        }
    }

    // ------------------------------------------------------------------ Einstellungen

    private func loadPrefs() {
        func get(_ k: String, _ d: CGFloat) -> CGFloat {
            prefs.object(forKey: k) == nil ? d : CGFloat(prefs.double(forKey: k))
        }
        params.horizon = get("horizon", 0.5)
        params.laneWidth = get("laneWidth", 0.8)
        params.laneCenter = get("laneCenter", 0.5)
        zoomPref = get("zoom", 1)
        shared.set(params: params, zoom: 1)
    }

    private func savePrefs() {
        prefs.set(Double(params.horizon), forKey: "horizon")
        prefs.set(Double(params.laneWidth), forKey: "laneWidth")
        prefs.set(Double(params.laneCenter), forKey: "laneCenter")
        prefs.set(Double(zoomPref), forKey: "zoom")
    }
}
