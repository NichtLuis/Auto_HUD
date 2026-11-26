package de.luis.autohud

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.roundToInt

/** YOLO (ONNX) findet Autos im Bild. */
class Detector(ctx: Context, private val size: Int) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val letterbox = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(letterbox)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val pixels = IntArray(size * size)
    private val input = FloatBuffer.allocate(3 * size * size)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(ctx.assets.open("yolo.onnx").readBytes(), opts)
        inputName = session.inputNames.first()
    }

    fun detect(bmp: Bitmap, conf: Float = 0.35f): List<RectF> {
        // Letterbox: Bild ohne Verzerrung auf size x size bringen, Rand grau auffuellen
        val scale = min(size.toFloat() / bmp.width, size.toFloat() / bmp.height)
        val nw = (bmp.width * scale).roundToInt()
        val nh = (bmp.height * scale).roundToInt()
        val padX = (size - nw) / 2f
        val padY = (size - nh) / 2f
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(bmp, null, RectF(padX, padY, padX + nw, padY + nh), paint)

        letterbox.getPixels(pixels, 0, size, 0, 0, size, size)
        val area = size * size
        for (i in 0 until area) {
            val c = pixels[i]
            input.put(i, ((c shr 16) and 0xFF) / 255f)
            input.put(area + i, ((c shr 8) and 0xFF) / 255f)
            input.put(2 * area + i, (c and 0xFF) / 255f)
        }
        input.rewind()

        val found = ArrayList<Pair<RectF, Float>>()
        OnnxTensor.createTensor(env, input, longArrayOf(1, 3, size.toLong(), size.toLong())).use { t ->
            session.run(mapOf(inputName to t)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val out = (res[0].value as Array<Array<FloatArray>>)[0] // [4 + 80 Klassen][Kandidaten]
                val n = out[0].size
                val scores = out[4 + CAR_CLASS]
                for (i in 0 until n) {
                    val s = scores[i]
                    if (s < conf) continue
                    val cx = out[0][i]
                    val cy = out[1][i]
                    val w = out[2][i]
                    val h = out[3][i]
                    val x1 = ((cx - w / 2 - padX) / scale).coerceIn(0f, bmp.width.toFloat())
                    val y1 = ((cy - h / 2 - padY) / scale).coerceIn(0f, bmp.height.toFloat())
                    val x2 = ((cx + w / 2 - padX) / scale).coerceIn(0f, bmp.width.toFloat())
                    val y2 = ((cy + h / 2 - padY) / scale).coerceIn(0f, bmp.height.toFloat())
                    if (x2 - x1 > 4 && y2 - y1 > 4) found += RectF(x1, y1, x2, y2) to s
                }
            }
        }
        return nms(found, 0.5f)
    }

    private fun nms(c: List<Pair<RectF, Float>>, thr: Float): List<RectF> {
        val keep = ArrayList<RectF>()
        for ((b, _) in c.sortedByDescending { it.second }) {
            if (keep.none { iou(it, b) > thr }) keep += b
            if (keep.size >= 30) break
        }
        return keep
    }

    companion object {
        const val CAR_CLASS = 2 // "car" im COCO-Datensatz
    }
}
