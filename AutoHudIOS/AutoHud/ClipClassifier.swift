import CoreGraphics
import Foundation
import OnnxRuntimeBindings

/// Bildteil von CLIP. Vergleicht den Ausschnitt mit den vorberechneten
/// Beschreibungen aller Modelle (text_emb.bin) und liefert Wahrscheinlichkeiten.
final class ClipClassifier {
    static let S = 224
    static let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    static let std: [Float] = [0.26862954, 0.26130258, 0.27577711]

    private let db: CarDb
    private let session: ORTSession
    private let inputName: String
    private let outputName: String
    private let canvas = TensorCanvas(size: ClipClassifier.S)

    init(env: ORTEnv, db: CarDb) throws {
        self.db = db
        let opts = try ORTSessionOptions()
        try opts.setIntraOpNumThreads(4)
        try opts.setGraphOptimizationLevel(.all)
        let sess = try ORTSession(env: env, modelPath: try modelPath("clip_visual", "onnx"), sessionOptions: opts)
        inputName = try sess.inputNames().first ?? "image"
        outputName = try sess.outputNames().first ?? "emb"
        session = sess
    }

    func classify(_ crop: CGImage) throws -> [Float] {
        let S = CGFloat(ClipClassifier.S)
        // kuerzere Seite auf 224, dann mittig 224x224 ausschneiden (wie beim Training von CLIP)
        let s = S / CGFloat(min(crop.width, crop.height))
        let w = max(S, (CGFloat(crop.width) * s).rounded())
        let h = max(S, (CGFloat(crop.height) * s).rounded())
        canvas.draw(crop, in: CGRect(x: -(w - S) / 2, y: -(h - S) / 2, width: w, height: h), fill: nil)
        canvas.fillTensor(mean: ClipClassifier.mean, std: ClipClassifier.std)

        let n = NSNumber(value: ClipClassifier.S)
        let input = try ORTValue(tensorData: canvas.data, elementType: .float, shape: [1, 3, n, n])
        let res = try session.run(withInputs: [inputName: input], outputNames: [outputName], runOptions: nil)
        guard let out = res[outputName] else { return [] }
        let data = try out.tensorData()
        let dim = db.dim
        guard data.length >= dim * MemoryLayout<Float>.size else { return [] }
        let emb = data.bytes.assumingMemoryBound(to: Float.self)

        // Aehnlichkeit zu jedem Modell, dann Softmax
        let count = db.cars.count
        var logits = [Float](repeating: 0, count: count)
        var maxL = -Float.infinity
        db.textEmb.withUnsafeBufferPointer { t in
            for k in 0..<count {
                var dot: Float = 0
                let base = k * dim
                for d in 0..<dim { dot += t[base + d] * emb[d] }
                logits[k] = 100 * dot
                if logits[k] > maxL { maxL = logits[k] }
            }
        }
        var sum: Float = 0
        for k in 0..<count {
            logits[k] = exp(logits[k] - maxL)
            sum += logits[k]
        }
        for k in 0..<count { logits[k] /= sum }
        return logits
    }
}
