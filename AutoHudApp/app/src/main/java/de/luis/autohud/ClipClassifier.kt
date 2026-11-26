package de.luis.autohud

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Bildteil von CLIP. Vergleicht den Ausschnitt mit den vorberechneten
 * Beschreibungen aller Modelle (text_emb.bin) und liefert Wahrscheinlichkeiten.
 */
class ClipClassifier(ctx: Context, private val db: CarDb) {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    private val pixels = IntArray(S * S)
    private val input = FloatBuffer.allocate(3 * S * S)

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(ctx.assets.open("clip_visual.onnx").readBytes(), opts)
        inputName = session.inputNames.first()
    }

    fun classify(crop: Bitmap): FloatArray {
        // kuerzere Seite auf 224, dann mittig 224x224 ausschneiden (wie beim Training von CLIP)
        val s = S.toFloat() / min(crop.width, crop.height)
        val w = max(S, (crop.width * s).roundToInt())
        val h = max(S, (crop.height * s).roundToInt())
        val scaled = Bitmap.createScaledBitmap(crop, w, h, true)
        scaled.getPixels(pixels, 0, S, (w - S) / 2, (h - S) / 2, S, S)

        val area = S * S
        for (i in 0 until area) {
            val c = pixels[i]
            input.put(i, (((c shr 16) and 0xFF) / 255f - MEAN[0]) / STD[0])
            input.put(area + i, (((c shr 8) and 0xFF) / 255f - MEAN[1]) / STD[1])
            input.put(2 * area + i, ((c and 0xFF) / 255f - MEAN[2]) / STD[2])
        }
        input.rewind()

        val emb: FloatArray =
            OnnxTensor.createTensor(env, input, longArrayOf(1, 3, S.toLong(), S.toLong())).use { t ->
                session.run(mapOf(inputName to t)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    (res[0].value as Array<FloatArray>)[0].copyOf()
                }
            }

        // Aehnlichkeit zu jedem Modell, dann Softmax
        val n = db.textEmb.size
        val logits = FloatArray(n)
        var maxL = Float.NEGATIVE_INFINITY
        for (k in 0 until n) {
            val row = db.textEmb[k]
            var dot = 0f
            for (d in row.indices) dot += row[d] * emb[d]
            logits[k] = 100f * dot
            if (logits[k] > maxL) maxL = logits[k]
        }
        var sum = 0f
        for (k in 0 until n) {
            logits[k] = exp(logits[k] - maxL)
            sum += logits[k]
        }
        for (k in 0 until n) logits[k] /= sum
        return logits
    }

    companion object {
        const val S = 224
        val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
    }
}
