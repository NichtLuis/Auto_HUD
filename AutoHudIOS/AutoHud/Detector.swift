import CoreGraphics
import Foundation
import OnnxRuntimeBindings

/// YOLO (ONNX) findet Autos im Bild.
final class Detector {
    static let carClass = 2 // "car" im COCO-Datensatz

    private let session: ORTSession
    private let inputName: String
    private let outputName: String
    private let canvas: TensorCanvas
    private let size: Int

    init(env: ORTEnv, size: Int) throws {
        self.size = size
        let opts = try ORTSessionOptions()
        try opts.setIntraOpNumThreads(4)
        try opts.setGraphOptimizationLevel(.all)
        let sess = try ORTSession(env: env, modelPath: try modelPath("yolo", "onnx"), sessionOptions: opts)
        inputName = try sess.inputNames().first ?? "images"
        outputName = try sess.outputNames().first ?? "output0"
        session = sess
        canvas = TensorCanvas(size: size)
    }

    func detect(_ img: CGImage, conf: Float = 0.35) throws -> [CGRect] {
        let W = CGFloat(img.width), H = CGFloat(img.height), S = CGFloat(size)
        // Letterbox: Bild ohne Verzerrung auf size x size bringen, Rand grau auffuellen
        let scale = min(S / W, S / H)
        let nw = (W * scale).rounded()
        let nh = (H * scale).rounded()
        let padX = (S - nw) / 2
        let padY = (S - nh) / 2
        canvas.draw(img, in: CGRect(x: padX, y: padY, width: nw, height: nh), fill: 114.0 / 255.0)
        canvas.fillTensor()

        let shape: [NSNumber] = [1, 3, NSNumber(value: size), NSNumber(value: size)]
        let input = try ORTValue(tensorData: canvas.data, elementType: .float, shape: shape)
        let res = try session.run(withInputs: [inputName: input], outputNames: [outputName], runOptions: nil)
        guard let out = res[outputName] else { return [] }
        let data = try out.tensorData()

        // Ausgabe [1][4 + 80 Klassen][Kandidaten]
        let channels = 84
        let n = data.length / MemoryLayout<Float>.size / channels
        let o = data.bytes.assumingMemoryBound(to: Float.self)
        let scoreRow = (4 + Detector.carClass) * n

        var found: [(CGRect, Float)] = []
        for i in 0..<n {
            let s = o[scoreRow + i]
            if s < conf { continue }
            let cx = CGFloat(o[i]), cy = CGFloat(o[n + i])
            let w = CGFloat(o[2 * n + i]), h = CGFloat(o[3 * n + i])
            let x1 = min(max((cx - w / 2 - padX) / scale, 0), W)
            let y1 = min(max((cy - h / 2 - padY) / scale, 0), H)
            let x2 = min(max((cx + w / 2 - padX) / scale, 0), W)
            let y2 = min(max((cy + h / 2 - padY) / scale, 0), H)
            if x2 - x1 > 4 && y2 - y1 > 4 {
                found.append((CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1), s))
            }
        }
        return nms(found, thr: 0.5)
    }

    private func nms(_ c: [(CGRect, Float)], thr: CGFloat) -> [CGRect] {
        var keep: [CGRect] = []
        for (b, _) in c.sorted(by: { $0.1 > $1.1 }) {
            if !keep.contains(where: { iou($0, b) > thr }) { keep.append(b) }
            if keep.count >= 30 { break }
        }
        return keep
    }
}
