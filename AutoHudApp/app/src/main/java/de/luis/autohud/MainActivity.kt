package de.luis.autohud

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.CheckBox
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.io.FileNotFoundException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var preview: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var settings: LinearLayout
    private val analysisExec: ExecutorService = Executors.newSingleThreadExecutor()

    @Volatile private var engine: Engine? = null
    private val params = LaneParams()
    private var camera: Camera? = null
    private var zoomPref = 1f            // gewuenschter Zoom (Einstellung)
    @Volatile private var currentZoom = 1f // tatsaechlicher Zoom der Kamera
    private var zoomApplied = false

    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) startCamera() else overlay.status = "Ohne Kamera-Berechtigung geht es nicht"
        overlay.invalidate()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        loadPrefs()
        buildUi()
        goFullscreen()

        overlay.status = "Lade Modelle ..."
        // Modelle laden dauert ein paar Sekunden, deshalb nicht im UI-Thread
        Executors.newSingleThreadExecutor().execute {
            try {
                val e = Engine(this)
                e.params = params
                e.zoom = currentZoom
                e.useOcr = getPrefs().getBoolean("ocr", true)
                engine = e
                runOnUiThread { overlay.status = null; overlay.invalidate() }
            } catch (ex: FileNotFoundException) {
                runOnUiThread {
                    overlay.status = "Modelle fehlen: erst export_mobile.py am PC ausfuehren"
                    overlay.invalidate()
                }
            } catch (ex: Exception) {
                Log.e(Engine.TAG, "Laden fehlgeschlagen", ex)
                runOnUiThread { overlay.status = "Fehler: ${ex.message}"; overlay.invalidate() }
            }
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    // ------------------------------------------------------------------ Oberflaeche

    private fun buildUi() {
        val root = FrameLayout(this).apply { setBackgroundColor(Color.BLACK) }
        preview = PreviewView(this).apply { scaleType = PreviewView.ScaleType.FILL_CENTER }
        overlay = OverlayView(this).apply {
            params = this@MainActivity.params
            hudMode = getPrefs().getBoolean("hud", true)
            // Tippen wechselt zwischen schwarzem HUD und Kamerabild
            setOnClickListener {
                hudMode = !hudMode
                getPrefs().edit().putBoolean("hud", hudMode).apply()
                invalidate()
            }
        }
        root.addView(preview, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlay, FrameLayout.LayoutParams(-1, -1))

        settings = buildSettings()
        root.addView(settings, FrameLayout.LayoutParams(dp(360), -2, Gravity.END or Gravity.CENTER_VERTICAL))

        val gear = TextView(this).apply {
            text = "⚙"
            textSize = 26f
            setTextColor(Color.rgb(80, 255, 80))
            setPadding(dp(16), dp(8), dp(16), dp(8))
            setOnClickListener { toggleSettings() }
        }
        root.addView(gear, FrameLayout.LayoutParams(-2, -2, Gravity.END or Gravity.TOP))
        setContentView(root)
    }

    private fun buildSettings(): LinearLayout {
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.argb(220, 20, 20, 20))
            setPadding(dp(16), dp(12), dp(16), dp(12))
            visibility = View.GONE
        }
        // lo/hi statt min/max, weil SeekBar selbst Eigenschaften namens min und max hat
        fun slider(label: String, lo: Float, hi: Float, get: () -> Float, set: (Float) -> Unit) {
            val tv = TextView(this).apply { setTextColor(Color.WHITE) }
            fun show() { tv.text = "%s: %.2f".format(label, get()) }
            show()
            val sb = SeekBar(this).apply {
                this.max = 100
                progress = (((get() - lo) / (hi - lo)) * 100).toInt().coerceIn(0, 100)
                setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(s: SeekBar, p: Int, fromUser: Boolean) {
                        set(lo + (hi - lo) * p / 100f)
                        show()
                        savePrefs()
                        // "overlay" allein waere hier die ViewOverlay-Eigenschaft der SeekBar
                        this@MainActivity.overlay.invalidate()
                    }
                    override fun onStartTrackingTouch(s: SeekBar) {}
                    override fun onStopTrackingTouch(s: SeekBar) {}
                })
            }
            panel.addView(tv)
            panel.addView(sb)
        }
        panel.addView(TextView(this).apply {
            text = "Spuren einstellen (gelbe Linien auf die echten Spuren legen)"
            setTextColor(Color.rgb(255, 200, 0))
        })
        slider("Horizont", 0.2f, 0.8f, { params.horizon }) { params.horizon = it }
        slider("Spurbreite", 0.3f, 1.6f, { params.laneWidth }) { params.laneWidth = it }
        slider("Spurmitte", 0.3f, 0.7f, { params.laneCenter }) { params.laneCenter = it }
        panel.addView(TextView(this).apply {
            text = "Zoom fuer weiter entfernte Autos (Spuren werden automatisch umgerechnet)"
            setTextColor(Color.rgb(255, 200, 0))
        })
        slider("Zoom", 1f, 8f, { zoomPref }) { zoomPref = it; applyZoom() }
        panel.addView(CheckBox(this).apply {
            text = "Schriftzuege lesen (RS6, M2, GTI ...)"
            setTextColor(Color.WHITE)
            isChecked = getPrefs().getBoolean("ocr", true)
            setOnCheckedChangeListener { _, on ->
                engine?.useOcr = on
                getPrefs().edit().putBoolean("ocr", on).apply()
            }
        })
        return panel
    }

    private fun toggleSettings() {
        val open = settings.visibility != View.VISIBLE
        settings.visibility = if (open) View.VISIBLE else View.GONE
        // beim Einstellen Kamerabild mit Hilfslinien zeigen
        overlay.showGuides = open
        if (open) overlay.hudMode = false
        overlay.invalidate()
    }

    private fun goFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, window.decorView).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    // ------------------------------------------------------------------ Kamera

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            val selector169 = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                .build()
            val previewUc = Preview.Builder().setResolutionSelector(selector169).build()
            previewUc.setSurfaceProvider(preview.surfaceProvider)
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                        .setResolutionStrategy(
                            ResolutionStrategy(Size(1280, 720),
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                        ).build()
                )
                // immer nur das neueste Bild verarbeiten, alte verwerfen (Echtzeit)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(analysisExec) { analyze(it) }
            try {
                provider.unbindAll()
                val cam = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, previewUc, analysis)
                camera = cam
                // tatsaechlichen Zoom an Erkennung und Anzeige weitergeben
                cam.cameraInfo.zoomState.observe(this) { zs ->
                    currentZoom = zs.zoomRatio
                    engine?.zoom = zs.zoomRatio
                    overlay.zoom = zs.zoomRatio
                    overlay.invalidate()
                    if (!zoomApplied) { // gespeicherten Zoom setzen, sobald die Kamera ihre Grenzen kennt
                        zoomApplied = true
                        applyZoom()
                    }
                }
            } catch (e: Exception) {
                Log.e(Engine.TAG, "Kamera-Start fehlgeschlagen", e)
                overlay.status = "Kamera-Fehler: ${e.message}"
                overlay.invalidate()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    /** Setzt den Zoom, begrenzt auf das, was die Kamera kann. Viele Handys wechseln dabei
     *  automatisch auf das Teleobjektiv, das ist schaerfer als reiner Digitalzoom. */
    private fun applyZoom() {
        val cam = camera ?: return
        val zs = cam.cameraInfo.zoomState.value
        val lo = zs?.minZoomRatio ?: 1f
        val hi = zs?.maxZoomRatio ?: 1f
        cam.cameraControl.setZoomRatio(zoomPref.coerceIn(lo, hi))
    }

    private fun analyze(proxy: ImageProxy) {
        val e = engine
        if (e == null) {
            proxy.close()
            return
        }
        val rot = proxy.imageInfo.rotationDegrees
        var bmp = proxy.toBitmap()
        proxy.close()
        if (rot != 0) {
            val m = Matrix().apply { postRotate(rot.toFloat()) }
            bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        }
        try {
            val f = e.process(bmp)
            overlay.post {
                overlay.frame = f
                overlay.invalidate()
            }
        } catch (ex: Exception) {
            Log.e(Engine.TAG, "Verarbeitung fehlgeschlagen", ex)
        }
    }

    // ------------------------------------------------------------------ Einstellungen

    private fun getPrefs() = getSharedPreferences("autohud", MODE_PRIVATE)

    private fun loadPrefs() {
        val p = getPrefs()
        params.horizon = p.getFloat("horizon", 0.5f)
        params.laneWidth = p.getFloat("laneWidth", 0.8f)
        params.laneCenter = p.getFloat("laneCenter", 0.5f)
        zoomPref = p.getFloat("zoom", 1f)
    }

    private fun savePrefs() {
        getPrefs().edit()
            .putFloat("horizon", params.horizon)
            .putFloat("laneWidth", params.laneWidth)
            .putFloat("laneCenter", params.laneCenter)
            .putFloat("zoom", zoomPref)
            .apply()
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        super.onDestroy()
        analysisExec.shutdown()
        engine?.close()
    }
}
