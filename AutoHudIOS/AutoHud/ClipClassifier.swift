import CoreGraphics
import CoreML
import Foundation

/// Bildteil von CLIP (Core ML). Vergleicht den Ausschnitt mit den vorberechneten
/// Beschreibungen aller Modelle (text_emb.bin) und liefert Wahrscheinlichkeiten.
final class ClipClassifier {
    static let S = 224
    static let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    static let std: [Float] = [0.26862954, 0.26130258, 0.27577711]

    private let db: CarDb
    private let model: MLModel
    private let canvas: TensorCanvas
    private let input: MLMultiArray

    init(db: CarDb) throws {
        self.db = db
        model = try ML.load("clip_visual")
        let c = TensorCanvas(size: ClipClassifier.S)
        canvas = c
        input = try ML.input(c)
    }

    func classify(_ crop: CGImage) throws -> [Float] {
        let S = CGFloat(ClipClassifier.S)
        // kuerzere Seite auf 224, dann mittig 224x224 ausschneiden (wie beim Training von CLIP)
        let s = S / CGFloat(min(crop.width, crop.height))
        let w = max(S, (CGFloat(crop.width) * s).rounded())
        let h = max(S, (CGFloat(crop.height) * s).rounded())
        canvas.draw(crop, in: CGRect(x: -(w - S) / 2, y: -(h - S) / 2, width: w, height: h), fill: nil)
        canvas.fillTensor(mean: ClipClassifier.mean, std: ClipClassifier.std)

        guard let out = try ML.run(model, input: "image", input, output: "emb") else { return [] }
        let emb = ML.floats(out)
        let dim = db.dim
        guard emb.count >= dim else { return [] }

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
