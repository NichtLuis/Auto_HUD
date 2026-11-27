import CoreML
import Foundation

enum ML {
    /// Laedt ein vorkompiliertes Core-ML-Modell (Models/<name>.mlmodelc), Neural Engine wenn moeglich.
    static func load(_ name: String) throws -> MLModel {
        let url = URL(fileURLWithPath: try modelPath(name, "mlmodelc"))
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .all
        return try MLModel(contentsOf: url, configuration: cfg)
    }

    /// Eingabe-Array, das direkt auf den Puffer des TensorCanvas zeigt (kein Kopieren).
    static func input(_ canvas: TensorCanvas) throws -> MLMultiArray {
        let s = canvas.size
        return try MLMultiArray(dataPointer: canvas.data.mutableBytes,
                                shape: [1, 3, NSNumber(value: s), NSNumber(value: s)],
                                dataType: .float32,
                                strides: [NSNumber(value: 3 * s * s), NSNumber(value: s * s), NSNumber(value: s), 1],
                                deallocator: nil)
    }

    static func run(_ model: MLModel, input name: String, _ arr: MLMultiArray, output: String) throws -> MLMultiArray? {
        let prov = try MLDictionaryFeatureProvider(dictionary: [name: MLFeatureValue(multiArray: arr)])
        return try model.prediction(from: prov).featureValue(for: output)?.multiArrayValue
    }

    /// Kopiert ein MLMultiArray in ein dichtes Float-Array (beachtet Strides und Datentyp).
    static func floats(_ a: MLMultiArray) -> [Float] {
        let shape = a.shape.map { $0.intValue }
        let strides = a.strides.map { $0.intValue }
        let n = shape.reduce(1, *)
        var out = [Float](repeating: 0, count: n)
        let raw = a.dataPointer

        // Schneller Weg: float32 und lueckenlos gespeichert
        var dense = true
        var expect = 1
        for d in stride(from: shape.count - 1, through: 0, by: -1) {
            if shape[d] > 1 && strides[d] != expect { dense = false }
            expect *= shape[d]
        }
        if dense && a.dataType == .float32 {
            let p = raw.assumingMemoryBound(to: Float.self)
            for i in 0..<n { out[i] = p[i] }
            return out
        }

        let get: (Int) -> Float
        switch a.dataType {
        case .float32:
            let p = raw.assumingMemoryBound(to: Float.self)
            get = { p[$0] }
        case .double:
            let p = raw.assumingMemoryBound(to: Double.self)
            get = { Float(p[$0]) }
        case .float16:
            let p = raw.assumingMemoryBound(to: Float16.self)
            get = { Float(p[$0]) }
        default:
            get = { a[$0].floatValue }
        }
        for k in 0..<n {
            var r = k
            var off = 0
            for d in stride(from: shape.count - 1, through: 0, by: -1) {
                off += (r % shape[d]) * strides[d]
                r /= shape[d]
            }
            out[k] = get(off)
        }
        return out
    }
}
