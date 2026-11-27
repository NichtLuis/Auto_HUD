package de.luis.autohud

import android.graphics.Bitmap
import android.graphics.RectF
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

fun iou(a: RectF, b: RectF): Float {
    val ix = max(0f, min(a.right, b.right) - max(a.left, b.left))
    val iy = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
    val inter = ix * iy
    val union = a.width() * a.height() + b.width() * b.height() - inter
    return if (union <= 0f) 0f else inter / union
}

/** Schneidet einen Bereich aus, mit etwas Rand rundherum (pad = Anteil der Boxgroesse). */
fun cropBox(bmp: Bitmap, box: RectF, pad: Float = 0f, topFraction: Float = 0f): Bitmap? {
    val px = box.width() * pad
    val py = box.height() * pad
    val l = max(0, (box.left - px).toInt())
    val t = max(0, (box.top + box.height() * topFraction - py).toInt())
    val r = min(bmp.width, (box.right + px).toInt())
    val b = min(bmp.height, (box.bottom + py).toInt())
    if (r - l < 8 || b - t < 8) return null
    return Bitmap.createBitmap(bmp, l, t, r - l, b - t)
}

/** Einstellbare Spur-Geometrie, gleiche Bedeutung wie --horizon / --lane-width / --lane-center in hud.py */
data class LaneParams(
    var horizon: Float = 0.5f,
    var laneWidth: Float = 0.8f,
    var laneCenter: Float = 0.5f,
)

/**
 * Rechnet die (bei 1x eingestellten) Spur-Parameter auf eine Zoomstufe um.
 * Zoom vergroessert um die Bildmitte: Horizont und Spurmitte wandern nach aussen,
 * die Spurbreite am unteren Bildrand waechst mit.
 */
fun LaneParams.forZoom(z: Float): LaneParams {
    if (z <= 1.01f) return copy()
    val h = 0.5f + (horizon - 0.5f) * z
    val c = 0.5f + (laneCenter - 0.5f) * z
    val lw = if (horizon < 0.99f) laneWidth * (1f - h) / (1f - horizon) else laneWidth
    return LaneParams(h, lw, c)
}

object Lanes {
    val ORDER = intArrayOf(-1, 0, 1) // links, eigene Spur, rechts

    /** -1 links, 0 eigene Spur, 1 rechts, null = zu weit aussen oder ueber dem Horizont */
    fun laneOf(b: RectF, w: Int, h: Int, p: LaneParams): Int? {
        val vx = p.laneCenter * w
        val hy = p.horizon * h
        if (b.bottom <= hy + 2f) return null
        val laneW = p.laneWidth * w * (b.bottom - hy) / (h - hy)
        val off = (b.centerX() - vx) / laneW
        if (abs(off) >= 1.5f) return null
        return when {
            off < -0.5f -> -1
            off > 0.5f -> 1
            else -> 0
        }
    }
}
