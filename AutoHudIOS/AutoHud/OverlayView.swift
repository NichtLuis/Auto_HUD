import UIKit

/// Zeichnet das Spur-HUD: drei Zeilen mit Pfeil (links, eigene Spur, rechts).
/// hudMode = true: schwarzer Hintergrund, nur die drei Zeilen.
/// hudMode = false: Kamerabild sichtbar, dazu Boxen und das Panel oben links.
final class OverlayView: UIView {
    var frameData: HudFrame?
    var hudMode = true
    var showGuides = false
    var params = LaneParams()
    var zoom: CGFloat = 1
    var status: String?

    private let green = UIColor(red: 80 / 255, green: 1, blue: 80 / 255, alpha: 1)
    private let dim = UIColor(red: 40 / 255, green: 110 / 255, blue: 40 / 255, alpha: 1)
    private let yellow = UIColor(red: 1, green: 200 / 255, blue: 0, alpha: 1)

    override init(frame: CGRect) {
        super.init(frame: frame)
        isOpaque = false
        backgroundColor = .clear
        contentMode = .redraw
    }

    required init?(coder: NSCoder) { fatalError() }

    override func draw(_ rect: CGRect) {
        guard let c = UIGraphicsGetCurrentContext() else { return }
        let w = bounds.width, h = bounds.height
        let f = frameData

        if hudMode {
            c.setFillColor(UIColor.black.cgColor)
            c.fill(bounds)
        }

        // Kamerabild-Modus: Boxen und Hilfslinien ueber dem Vorschaubild
        if !hudMode, let f = f {
            // Vorschau fuellt die Ansicht (aspectFill), Ueberstand wird abgeschnitten
            let s = max(w / CGFloat(f.imgW), h / CGFloat(f.imgH))
            let dx = (w - CGFloat(f.imgW) * s) / 2
            let dy = (h - CGFloat(f.imgH) * s) / 2
            func mx(_ x: CGFloat) -> CGFloat { dx + x * s }
            func my(_ y: CGFloat) -> CGFloat { dy + y * s }

            if showGuides {
                let p = params.forZoom(zoom)
                let vx = p.laneCenter * CGFloat(f.imgW)
                let hy = p.horizon * CGFloat(f.imgH)
                let lw = p.laneWidth * CGFloat(f.imgW)
                c.setStrokeColor(yellow.cgColor)
                c.setLineWidth(2)
                c.move(to: CGPoint(x: 0, y: my(hy)))
                c.addLine(to: CGPoint(x: w, y: my(hy)))
                for k: CGFloat in [-1.5, -0.5, 0.5, 1.5] {
                    c.move(to: CGPoint(x: mx(vx), y: my(hy)))
                    c.addLine(to: CGPoint(x: mx(vx + k * lw), y: my(CGFloat(f.imgH))))
                }
                c.strokePath()
            }
            let smallFont = UIFont.systemFont(ofSize: h / 32)
            for v in f.cars {
                let nearest = v.lane != nil && f.lanes[v.lane!]?.id == v.id
                c.setStrokeColor((nearest ? green : dim).cgColor)
                c.setLineWidth(nearest ? 3 : 1)
                c.stroke(CGRect(x: mx(v.box.minX), y: my(v.box.minY),
                                width: v.box.width * s, height: v.box.height * s))
                let tag: String
                switch v.lane {
                case -1: tag = "L"
                case 0: tag = "M"
                case 1: tag = "R"
                default: tag = "-"
                }
                drawText(String(format: "%@ %.2f", tag, v.conf), x: mx(v.box.minX), baseline: my(v.box.minY) - 4,
                         font: smallFont, color: .white, shadow: true)
            }
        }

        // Die drei Spur-Zeilen
        let texts: [String] = Lanes.order.map { lane in
            guard let v = f?.lanes[lane] else { return "-" }
            return v.line ?? "erkenne..."
        }
        var ts = hudMode ? h / 9 : h / 17
        let margin = ts * 0.6
        var font = UIFont.boldSystemFont(ofSize: ts)
        let textX = margin + ts * 1.6
        let maxW = texts.map { measure($0, font) }.max() ?? 0
        if maxW > 0 && textX + maxW + margin > w { // zu breit: Schrift verkleinern
            ts *= (w - textX - margin) / maxW
            font = UIFont.boldSystemFont(ofSize: ts)
        }
        let rowH = ts * 1.7
        let top = hudMode ? (h - 3 * rowH) / 2 : margin * 0.5
        if !hudMode {
            let pw = min(w, margin + ts * 1.6 + (texts.map { measure($0, font) }.max() ?? 0) + margin)
            c.setFillColor(UIColor(white: 0, alpha: 150 / 255).cgColor)
            c.fill(CGRect(x: 0, y: 0, width: pw, height: top + 3 * rowH + margin * 0.3))
        }
        for (r, lane) in Lanes.order.enumerated() {
            let cy = top + rowH * CGFloat(r) + rowH / 2
            let active = f?.lanes[lane]?.line != nil
            let col = active ? green : dim
            drawArrow(c, cx: margin + ts * 0.55, cy: cy, size: ts * 1.05, dir: lane, color: col)
            drawText(texts[r], x: margin + ts * 1.6, baseline: cy + ts * 0.36, font: font, color: col)
        }

        if !hudMode, let f = f {
            let s = String(format: "%.1f FPS   YOLO %ld ms   CLIP %ld ms   Zoom %.1fx", f.fps, f.detMs, f.clipMs, zoom)
            drawText(s, x: margin, baseline: h - margin, font: UIFont.systemFont(ofSize: h / 30), color: .white,
                     shadow: true)
        }

        if let st = status {
            let sf = UIFont.boldSystemFont(ofSize: h / 18)
            let tw = measure(st, sf)
            drawText(st, x: max(8, (w - tw) / 2), baseline: h * 0.85, font: sf, color: .white)
        }
    }

    private func measure(_ s: String, _ font: UIFont) -> CGFloat {
        (s as NSString).size(withAttributes: [.font: font]).width
    }

    private func drawText(_ s: String, x: CGFloat, baseline: CGFloat, font: UIFont, color: UIColor,
                          shadow: Bool = false) {
        var attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: color]
        if shadow {
            let sh = NSShadow()
            sh.shadowBlurRadius = 3
            sh.shadowOffset = .zero
            sh.shadowColor = UIColor.black
            attrs[.shadow] = sh
        }
        (s as NSString).draw(at: CGPoint(x: x, y: baseline - font.ascender), withAttributes: attrs)
    }

    /// dir: -1 = schraeg links, 0 = geradeaus, 1 = schraeg rechts
    private func drawArrow(_ c: CGContext, cx: CGFloat, cy: CGFloat, size: CGFloat, dir: Int, color: UIColor) {
        c.setStrokeColor(color.cgColor)
        c.setLineWidth(size / 9)
        c.setLineCap(.round)
        c.setLineJoin(.round)
        let dx = 0.55 * CGFloat(dir) * size
        let x1 = cx - dx / 2, y1 = cy + size / 2
        let x2 = cx + dx / 2, y2 = cy - size / 2
        c.move(to: CGPoint(x: x1, y: y1))
        c.addLine(to: CGPoint(x: x2, y: y2))
        let ang = atan2(y2 - y1, x2 - x1)
        let head = size * 0.35
        for sgn: CGFloat in [-1, 1] {
            let a = ang + .pi + sgn * 0.5
            c.move(to: CGPoint(x: x2, y: y2))
            c.addLine(to: CGPoint(x: x2 + head * cos(a), y: y2 + head * sin(a)))
        }
        c.strokePath()
    }
}
