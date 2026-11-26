package de.luis.autohud

import android.content.Context
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class CarEntry(val name: String, val make: String, val model: String, val line: String)
data class Badge(val badge: String, val make: String, val name: String, val line: String)

/** Laedt cars.json und text_emb.bin, die export_mobile.py am PC erzeugt hat. */
class CarDb(ctx: Context) {
    val cars: List<CarEntry>
    val badges: Map<String, Badge>
    val dim: Int
    val yoloSize: Int
    val textEmb: Array<FloatArray>

    init {
        val json = JSONObject(ctx.assets.open("cars.json").bufferedReader(Charsets.UTF_8).readText())
        dim = json.getInt("dim")
        yoloSize = json.optInt("yolo_imgsz", 416)

        val arr = json.getJSONArray("cars")
        cars = (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            CarEntry(o.getString("name"), o.getString("make"), o.getString("model"), o.getString("line"))
        }

        val b = json.getJSONObject("badges")
        val map = HashMap<String, Badge>()
        for (k in b.keys()) {
            val o = b.getJSONObject(k)
            map[k.uppercase()] = Badge(k.uppercase(), o.getString("make"), o.getString("name"), o.getString("line"))
        }
        badges = map

        val bytes = ctx.assets.open("text_emb.bin").readBytes()
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        require(fb.remaining() == cars.size * dim) {
            "text_emb.bin passt nicht zu cars.json, bitte export_mobile.py nochmal ausfuehren"
        }
        textEmb = Array(cars.size) { FloatArray(dim).also { row -> fb.get(row) } }
    }
}
