import Foundation

struct CarEntry {
    let name: String
    let make: String
    let model: String
    let line: String
}

struct Badge {
    let badge: String
    let make: String
    let name: String
    let line: String
}

enum ModelError: LocalizedError {
    case missing(String)
    case broken(String)

    var errorDescription: String? {
        switch self {
        case .missing(let f): return "Modelle fehlen (\(f)). Bitte ueber GitHub Actions neu bauen."
        case .broken(let s): return s
        }
    }
}

/// Modelle liegen im Ordner "Models" in der App
func modelPath(_ name: String, _ ext: String) throws -> String {
    let p = Bundle.main.bundleURL.appendingPathComponent("Models/\(name).\(ext)").path
    guard FileManager.default.fileExists(atPath: p) else {
        throw ModelError.missing("\(name).\(ext)")
    }
    return p
}

/// Laedt cars.json und text_emb.bin, die export_mobile.py erzeugt hat.
final class CarDb {
    let cars: [CarEntry]
    let badges: [String: Badge]
    let dim: Int
    let yoloSize: Int
    /// alle Text-Embeddings hintereinander: cars.count x dim
    let textEmb: [Float]

    init() throws {
        let jsonData = try Data(contentsOf: URL(fileURLWithPath: try modelPath("cars", "json")))
        guard let json = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
              let dim = json["dim"] as? Int,
              let arr = json["cars"] as? [[String: Any]] else {
            throw ModelError.broken("cars.json ist kaputt")
        }
        self.dim = dim
        yoloSize = json["yolo_imgsz"] as? Int ?? 416

        let list = arr.map { o in
            CarEntry(name: o["name"] as? String ?? "?", make: o["make"] as? String ?? "",
                     model: o["model"] as? String ?? "", line: o["line"] as? String ?? "?")
        }
        cars = list

        var map: [String: Badge] = [:]
        if let b = json["badges"] as? [String: [String: Any]] {
            for (k, o) in b {
                let key = k.uppercased()
                map[key] = Badge(badge: key, make: o["make"] as? String ?? "",
                                 name: o["name"] as? String ?? "", line: o["line"] as? String ?? key)
            }
        }
        badges = map

        let bin = try Data(contentsOf: URL(fileURLWithPath: try modelPath("text_emb", "bin")))
        let floats: [Float] = bin.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        guard floats.count == list.count * dim else {
            throw ModelError.broken("text_emb.bin passt nicht zu cars.json")
        }
        textEmb = floats
    }
}
