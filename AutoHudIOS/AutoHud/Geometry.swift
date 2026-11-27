import CoreGraphics
import Foundation

func iou(_ a: CGRect, _ b: CGRect) -> CGFloat {
    let ix = max(0, min(a.maxX, b.maxX) - max(a.minX, b.minX))
    let iy = max(0, min(a.maxY, b.maxY) - max(a.minY, b.minY))
    let inter = ix * iy
    let union = a.width * a.height + b.width * b.height - inter
    return union <= 0 ? 0 : inter / union
}

/// Schneidet einen Bereich aus, mit etwas Rand rundherum (pad = Anteil der Boxgroesse).
/// Koordinaten wie im Bild: Ursprung oben links.
func cropBox(_ img: CGImage, _ box: CGRect, pad: CGFloat = 0, topFraction: CGFloat = 0) -> CGImage? {
    let px = box.width * pad
    let py = box.height * pad
    let l = max(0, Int(box.minX - px))
    let t = max(0, Int(box.minY + box.height * topFraction - py))
    let r = min(img.width, Int(box.maxX + px))
    let b = min(img.height, Int(box.maxY + py))
    if r - l < 8 || b - t < 8 { return nil }
    return img.cropping(to: CGRect(x: l, y: t, width: r - l, height: b - t))
}

/// Einstellbare Spur-Geometrie, gleiche Bedeutung wie --horizon / --lane-width / --lane-center in hud.py
struct LaneParams {
    var horizon: CGFloat = 0.5
    var laneWidth: CGFloat = 0.8
    var laneCenter: CGFloat = 0.5

    /// Rechnet die (bei 1x eingestellten) Parameter auf eine Zoomstufe um.
    func forZoom(_ z: CGFloat) -> LaneParams {
        if z <= 1.01 { return self }
        let h = 0.5 + (horizon - 0.5) * z
        let c = 0.5 + (laneCenter - 0.5) * z
        let lw = horizon < 0.99 ? laneWidth * (1 - h) / (1 - horizon) : laneWidth
        return LaneParams(horizon: h, laneWidth: lw, laneCenter: c)
    }
}

enum Lanes {
    static let order = [-1, 0, 1] // links, eigene Spur, rechts

    /// -1 links, 0 eigene Spur, 1 rechts, nil = zu weit aussen oder ueber dem Horizont
    static func laneOf(_ b: CGRect, w: Int, h: Int, p: LaneParams) -> Int? {
        let W = CGFloat(w), H = CGFloat(h)
        let vx = p.laneCenter * W
        let hy = p.horizon * H
        if b.maxY <= hy + 2 { return nil }
        let laneW = p.laneWidth * W * (b.maxY - hy) / (H - hy)
        let off = (b.midX - vx) / laneW
        if abs(off) >= 1.5 { return nil }
        if off < -0.5 { return -1 }
        if off > 0.5 { return 1 }
        return 0
    }
}

/// Zeichnet ein Bild in einen festen RGB-Puffer und schreibt es als Float-Tensor (1x3xSxS).
final class TensorCanvas {
    let size: Int
    let ctx: CGContext
    let data: NSMutableData

    init(size: Int) {
        self.size = size
        ctx = CGContext(data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4,
                        space: CGColorSpaceCreateDeviceRGB(),
                        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.interpolationQuality = .medium
        data = NSMutableData(length: 3 * size * size * MemoryLayout<Float>.size)!
    }

    /// rect in Koordinaten mit Ursprung oben links
    func draw(_ img: CGImage, in rect: CGRect, fill gray: CGFloat?) {
        let S = CGFloat(size)
        if let g = gray {
            ctx.setFillColor(red: g, green: g, blue: g, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: S, height: S))
        }
        ctx.draw(img, in: CGRect(x: rect.minX, y: S - rect.maxY, width: rect.width, height: rect.height))
    }

    /// Pixel nach (x/255 - mean) / std umrechnen, Kanaele hintereinander (RRR...GGG...BBB)
    func fillTensor(mean: [Float] = [0, 0, 0], std: [Float] = [1, 1, 1]) {
        let px = ctx.data!.assumingMemoryBound(to: UInt8.self)
        let f = data.mutableBytes.assumingMemoryBound(to: Float.self)
        let area = size * size
        let m0 = mean[0], m1 = mean[1], m2 = mean[2]
        let s0 = 1 / (255 * std[0]), s1 = 1 / (255 * std[1]), s2 = 1 / (255 * std[2])
        let o0 = m0 / std[0], o1 = m1 / std[1], o2 = m2 / std[2]
        for i in 0..<area {
            let p = i * 4
            f[i] = Float(px[p]) * s0 - o0
            f[area + i] = Float(px[p + 1]) * s1 - o1
            f[2 * area + i] = Float(px[p + 2]) * s2 - o2
        }
    }
}
