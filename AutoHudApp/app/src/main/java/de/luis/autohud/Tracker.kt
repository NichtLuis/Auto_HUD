package de.luis.autohud

import android.graphics.RectF

/** Merkt sich pro Auto die gesammelten Ergebnisse ueber mehrere Frames. */
class Track(val id: Int, var box: RectF, nClasses: Int) {
    val probSum = FloatArray(nClasses)
    var weight = 0f
    var votes = 0
    var lastCls = -1000L
    var lastOcr = -1000L
    var lastSeen = 0L

    @Volatile
    var badge: Badge? = null

    /** Index des wahrscheinlichsten Modells (oder null, wenn zu unsicher) und die Sicherheit */
    @Synchronized
    fun best(thr: Float, minVotes: Int): Pair<Int?, Float> {
        if (votes < minVotes || weight <= 0f) return null to 0f
        var bi = 0
        for (i in probSum.indices) if (probSum[i] > probSum[bi]) bi = i
        val c = probSum[bi] / weight
        return (if (c >= thr) bi else null) to c
    }

    @Synchronized
    fun addVote(p: FloatArray, w: Float) {
        for (i in p.indices) probSum[i] += w * p[i]
        weight += w
        votes++
    }
}

/** Einfaches Tracking: ordnet neue Boxen per Ueberlappung den bekannten Autos zu. */
class Tracker(private val nClasses: Int) {
    private val tracks = ArrayList<Track>()
    private var nextId = 1

    @Synchronized
    fun update(dets: List<RectF>, frame: Long): List<Track> {
        val pairs = ArrayList<Triple<Float, Int, Int>>() // iou, track-index, det-index
        for ((ti, t) in tracks.withIndex()) {
            for ((di, d) in dets.withIndex()) {
                val v = iou(t.box, d)
                if (v > 0.25f) pairs += Triple(v, ti, di)
            }
        }
        pairs.sortByDescending { it.first }
        val usedT = HashSet<Int>()
        val usedD = HashSet<Int>()
        for ((_, ti, di) in pairs) {
            if (ti in usedT || di in usedD) continue
            usedT += ti
            usedD += di
            tracks[ti].box = dets[di]
            tracks[ti].lastSeen = frame
        }
        for ((di, d) in dets.withIndex()) {
            if (di in usedD) continue
            tracks += Track(nextId++, d, nClasses).also { it.lastSeen = frame }
        }
        tracks.removeAll { frame - it.lastSeen > 10 }
        return tracks.filter { it.lastSeen == frame }
    }
}
