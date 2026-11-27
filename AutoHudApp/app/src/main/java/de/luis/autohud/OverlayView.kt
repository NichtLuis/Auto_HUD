package de.luis.autohud

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.view.View
import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Zeichnet das Spur-HUD: drei Zeilen mit Pfeil (links, eigene Spur, rechts).
 * hudMode = true: schwarzer Hintergrund, nur die drei Zeilen.
 * hudMode = false: Kamerabild sichtbar, dazu Boxen und das Panel oben links.
 */
class OverlayView(ctx: Context) : View(ctx) {
    var frame: HudFrame? = null
    var hudMode = true
    var showGuides = false
    var params = LaneParams()
    var zoom = 1f
    var status: String? = null

    private val green = Color.rgb(80, 255, 80)
    private val dim = Color.rgb(40, 110, 40)

    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.BOLD)
    }
    private val small = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        setShadowLayer(4f, 0f, 0f, Color.BLACK)
    }
    private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val panelBg = Paint().apply { color = Color.argb(150, 0, 0, 0) }
    private val guide = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 200, 0)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    override fun onDraw(c: Canvas) {
        super.onDraw(c)
        val w = width.toFloat()
        val h = height.toFloat()
        val f = frame

        if (hudMode) c.drawColor(Color.BLACK)

        // Kamerabild-Modus: Boxen und Hilfslinien ueber dem Vorschaubild
        if (!hudMode && f != null) {
            // PreviewView skaliert mit FILL_CENTER: Bild fuellt die Ansicht, Ueberstand wird abgeschnitten
            val s = max(w / f.imgW, h / f.imgH)
            val dx = (w - f.imgW * s) / 2f
            val dy = (h - f.imgH * s) / 2f
            fun mx(x: Float) = dx + x * s
            fun my(y: Float) = dy + y * s

            if (showGuides) {
                val p = params.forZoom(zoom)
                val vx = p.laneCenter * f.imgW
                val hy = p.horizon * f.imgH
                val lw = p.laneWidth * f.imgW
                c.drawLine(0f, my(hy), w, my(hy), guide)
                for (k in floatArrayOf(-1.5f, -0.5f, 0.5f, 1.5f)) {
                    c.drawLine(mx(vx), my(hy), mx(vx + k * lw), my(f.imgH.toFloat()), guide)
                }
            }
            small.textSize = h / 32f
            for (v in f.cars) {
                val nearest = v.lane != null && f.lanes[v.lane] === v
                stroke.color = if (nearest) green else dim
                stroke.strokeWidth = if (nearest) 6f else 2f
                c.drawRect(mx(v.box.left), my(v.box.top), mx(v.box.right), my(v.box.bottom), stroke)
                val tag = when (v.lane) { -1 -> "L"; 0 -> "M"; 1 -> "R"; else -> "-" }
                c.drawText("$tag ${"%.2f".format(v.conf)}", mx(v.box.left), my(v.box.top) - 8f, small)
            }
        }

        // Die drei Spur-Zeilen
        val texts = Lanes.ORDER.map { lane ->
            val v = f?.lanes?.get(lane)
            when {
                v == null -> "-"
                v.line == null -> "erkenne..."
                else -> v.line
            }
        }
        var ts = if (hudMode) h / 9f else h / 17f
        val margin = ts * 0.6f
        text.textSize = ts
        val textX = margin + ts * 1.6f
        val maxW = texts.maxOf { text.measureText(it) }
        if (textX + maxW + margin > w) { // zu breit: Schrift verkleinern
            ts *= (w - textX - margin) / maxW
            text.textSize = ts
        }
        val rowH = ts * 1.7f
        val top = if (hudMode) (h - 3 * rowH) / 2f else margin * 0.5f
        if (!hudMode) {
            c.drawRect(0f, 0f, min(w, margin + ts * 1.6f + texts.maxOf { text.measureText(it) } + margin),
                top + 3 * rowH + margin * 0.3f, panelBg)
        }
        for ((r, lane) in Lanes.ORDER.withIndex()) {
            val cy = top + rowH * r + rowH / 2f
            val active = f?.lanes?.get(lane)?.line != null
            val col = if (active) green else dim
            drawArrow(c, margin + ts * 0.55f, cy, ts * 1.05f, lane, col)
            text.color = col
            c.drawText(texts[r], margin + ts * 1.6f, cy + ts * 0.36f, text)
        }

        if (!hudMode && f != null) {
            small.textSize = h / 30f
            c.drawText("%.1f FPS   YOLO %d ms   CLIP %d ms   Zoom %.1fx".format(f.fps, f.detMs, f.clipMs, zoom),
                margin, h - margin, small)
        }

        status?.let {
            text.color = Color.WHITE
            text.textSize = h / 18f
            val tw = text.measureText(it)
            c.drawText(it, (w - tw) / 2f, h * 0.85f, text)
        }
    }

    /** dir: -1 = schraeg links, 0 = geradeaus, 1 = schraeg rechts */
    private fun drawArrow(c: Canvas, cx: Float, cy: Float, size: Float, dir: Int, color: Int) {
        stroke.color = color
        stroke.strokeWidth = size / 9f
        val dx = 0.55f * dir * size
        val x1 = cx - dx / 2f
        val y1 = cy + size / 2f
        val x2 = cx + dx / 2f
        val y2 = cy - size / 2f
        c.drawLine(x1, y1, x2, y2, stroke)
        val ang = atan2(y2 - y1, x2 - x1)
        val head = size * 0.35f
        for (sgn in floatArrayOf(-1f, 1f)) {
            val a = ang + PI.toFloat() + sgn * 0.5f
            c.drawLine(x2, y2, x2 + head * cos(a), y2 + head * sin(a), stroke)
        }
    }
}
