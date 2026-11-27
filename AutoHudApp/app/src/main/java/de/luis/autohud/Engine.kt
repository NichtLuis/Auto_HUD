package de.luis.autohud

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.concurrent.Executors
import kotlin.math.min

data class CarView(val box: RectF, val lane: Int?, val line: String?, val conf: Float)

data class HudFrame(
    val imgW: Int,
    val imgH: Int,
    val cars: List<CarView>,
    val lanes: Map<Int, CarView>, // naechstes Auto pro Spur (-1, 0, 1)
    val fps: Float,
    val detMs: Long,
    val clipMs: Long,
)

/**
 * Die ganze Erkennung, wie Pipeline in hud.py:
 * YOLO jedes Frame, CLIP und Texterkennung im Hintergrund, damit die Anzeige fluessig bleibt.
 */
class Engine(ctx: Context) {
    val db = CarDb(ctx)
    private val detector = Detector(ctx, db.yoloSize)
    private val clip = ClipClassifier(ctx, db)
    private val tracker = Tracker(db.cars.size)
    private val ocr = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    private val clipExec = Executors.newSingleThreadExecutor()

    @Volatile private var clipBusy = false
    @Volatile private var ocrBusy = false
    @Volatile private var clipMs = 0L

    @Volatile var params = LaneParams()
    @Volatile var zoom = 1f
    @Volatile var useOcr = true
    var thr = 0.2f      // Mindest-Sicherheit fuer eine Modellanzeige
    var every = 4       // jedes Auto hoechstens alle N Frames neu klassifizieren
    var minPx = 70f     // Mindestbreite eines Autos in Pixeln fuer CLIP
    private val minVotes = 2

    private var frameNo = 0L
    private var lastNs = 0L
    private var fps = 0f

    fun process(bmp: Bitmap): HudFrame {
        frameNo++
        val fn = frameNo
        val t0 = SystemClock.elapsedRealtime()
        val dets = detector.detect(bmp)
        val detMs = SystemClock.elapsedRealtime() - t0
        val tracks = tracker.update(dets, fn)

        // CLIP: immer nur ein Auto gleichzeitig im Hintergrund, das groesste (naechste) zuerst
        if (!clipBusy) {
            val t = tracks.filter { it.box.width() >= minPx && fn - it.lastCls >= every }
                .maxByOrNull { it.box.width() }
            val crop = t?.let { cropBox(bmp, it.box, pad = 0.08f) }
            if (t != null && crop != null) {
                t.lastCls = fn
                clipBusy = true
                val weight = min(t.box.width() / 250f, 1.5f) // nahe Autos zaehlen mehr
                clipExec.execute {
                    try {
                        val s = SystemClock.elapsedRealtime()
                        t.addVote(clip.classify(crop), weight)
                        clipMs = SystemClock.elapsedRealtime() - s
                    } catch (e: Exception) {
                        Log.e(TAG, "CLIP-Fehler", e)
                    } finally {
                        clipBusy = false
                    }
                }
            }
        }

        // Schriftzuege (RS6, M2, GTI ...) mit ML Kit lesen
        if (useOcr && !ocrBusy) {
            val t = tracks.filter { it.badge == null && it.box.width() >= 140f && fn - it.lastOcr >= every * 3L }
                .maxByOrNull { it.box.width() }
            val crop = t?.let { cropBox(bmp, it.box, topFraction = 0.25f) }
            if (t != null && crop != null) {
                t.lastOcr = fn
                ocrBusy = true
                ocr.process(InputImage.fromBitmap(crop, 0))
                    .addOnSuccessListener { applyBadge(t, it.text) }
                    .addOnCompleteListener { ocrBusy = false }
            }
        }

        val p = params.forZoom(zoom)
        val views = tracks.map { t ->
            val (line, conf) = describe(t)
            CarView(RectF(t.box), Lanes.laneOf(t.box, bmp.width, bmp.height, p), line, conf)
        }
        val lanes = HashMap<Int, CarView>()
        for (v in views) {
            val lane = v.lane ?: continue
            val cur = lanes[lane]
            if (cur == null || v.box.bottom > cur.box.bottom) lanes[lane] = v // unterste Kante = am naechsten
        }

        val now = System.nanoTime()
        if (lastNs > 0) {
            val inst = 1e9f / (now - lastNs)
            fps = if (fps == 0f) inst else 0.9f * fps + 0.1f * inst
        }
        lastNs = now
        return HudFrame(bmp.width, bmp.height, views, lanes, fps, detMs, clipMs)
    }

    private fun describe(t: Track): Pair<String?, Float> {
        val (idx, conf) = t.best(thr, minVotes)
        val car = idx?.let { db.cars[it] }
        val b = t.badge
        // Schriftzug gewinnt, ausser CLIP kennt schon genau dieses Modell ("M2 G87" ist genauer als "M2")
        if (b != null && !(car != null && car.model.uppercase() == b.badge)) return b.line to conf
        if (car != null) return car.line to conf
        return null to conf
    }

    private fun applyBadge(t: Track, text: String) {
        val (idx, _) = t.best(thr, minVotes)
        val make = idx?.let { db.cars[it].make }
        for (line in text.lines()) {
            val up = line.uppercase()
            val candidates = listOf(up.replace(" ", "")) + up.split(" ", "-")
            for (c in candidates) {
                val b = db.badges[c.filter { it.isLetterOrDigit() }] ?: continue
                // nur uebernehmen, wenn die Marke passt (schuetzt vor Kennzeichen-Fehllesungen)
                if (make == null || b.make.equals(make, ignoreCase = true)) {
                    t.badge = b
                    return
                }
            }
        }
    }

    fun close() {
        clipExec.shutdown()
        ocr.close()
    }

    companion object {
        const val TAG = "AutoHud"
    }
}
