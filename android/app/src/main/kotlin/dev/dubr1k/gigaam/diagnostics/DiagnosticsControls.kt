package dev.dubr1k.gigaam.diagnostics

import android.content.Intent
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import dev.dubr1k.gigaam.share.shareFileIntent
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
internal fun DiagnosticsControls() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var shown by remember { mutableStateOf(false) }
    var capturing by remember { mutableStateOf(Diagnostics.enabled) }
    var tail by remember { mutableStateOf("") }
    var exporting by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf(false) }

    TextButton(onClick = {
        shown = true
        scope.launch { tail = withContext(Dispatchers.IO) { Diagnostics.recent() } }
    }) { Text("Журнал / Diagnostics") }

    if (shown) AlertDialog(
        onDismissRequest = { shown = false },
        title = { Text("Журнал GigaAM / Hexagon") },
        text = {
            Column {
                Row {
                    Switch(checked = capturing, onCheckedChange = {
                        capturing = it
                        Diagnostics.setCapture(it)
                    })
                    Text("Подробная запись")
                }
                Text("Включи запись, повтори тест NPU или расшифровку и поделись ZIP. Аудио и текста расшифровки в нём нет.")
                TextButton(onClick = {
                    scope.launch { tail = withContext(Dispatchers.IO) { Diagnostics.recent() } }
                }) { Text("Обновить экран") }
                Text(
                    tail.ifBlank { "Пока нет записей" },
                    modifier = Modifier.heightIn(max = 200.dp).verticalScroll(rememberScrollState()),
                )
                if (error) Text("Не удалось создать или открыть ZIP")
            }
        },
        confirmButton = {
            TextButton(enabled = !exporting, onClick = {
                exporting = true
                error = false
                scope.launch {
                    try {
                        val file = withContext(Dispatchers.IO) { Diagnostics.export() }
                        context.startActivity(Intent.createChooser(shareFileIntent(context, file, "application/zip"), "Журнал GigaAM"))
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        error = true
                    } finally {
                        exporting = false
                    }
                }
            }) { Text(if (exporting) "Готовлю ZIP…" else "Поделиться ZIP") }
        },
        dismissButton = { TextButton(onClick = { shown = false }) { Text("Закрыть") } },
    )
}
