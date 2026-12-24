package ai.enr.rcp;

import ai.enr.core.json.Json;
import ai.enr.core.json.JsonArray;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonValue;
import org.eclipse.jface.dialogs.MessageDialog;
import org.eclipse.swt.SWT;
import org.eclipse.swt.custom.ScrolledComposite;
import org.eclipse.swt.graphics.Color;
import org.eclipse.swt.graphics.GC;
import org.eclipse.swt.graphics.Image;
import org.eclipse.swt.graphics.ImageLoader;
import org.eclipse.swt.graphics.Point;
import org.eclipse.swt.graphics.Rectangle;
import org.eclipse.swt.layout.FillLayout;
import org.eclipse.swt.layout.GridData;
import org.eclipse.swt.layout.GridLayout;
import org.eclipse.swt.widgets.Button;
import org.eclipse.swt.widgets.Combo;
import org.eclipse.swt.widgets.Composite;
import org.eclipse.swt.widgets.Display;
import org.eclipse.swt.widgets.FileDialog;
import org.eclipse.swt.widgets.Group;
import org.eclipse.swt.widgets.Label;
import org.eclipse.swt.widgets.Menu;
import org.eclipse.swt.widgets.MenuItem;
import org.eclipse.swt.widgets.Shell;
import org.eclipse.swt.widgets.TabFolder;
import org.eclipse.swt.widgets.TabItem;
import org.eclipse.swt.widgets.Table;
import org.eclipse.swt.widgets.TableColumn;
import org.eclipse.swt.widgets.TableItem;
import org.eclipse.swt.widgets.Text;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Native Eclipse SWT/JFace configuration UI for ENR. Shares the ENR
 * configuration service through the REST API (same service as ENR Web UI) and
 * never touches EVO-Code configuration.
 */
public final class EnrConfigurationApp {

    private static final String[] TABS = {
            "overview", "models", "providers", "context", "inference",
            "tools", "profiles", "diagnostics", "configuration", "clean"
    };
    private static final String[] TAB_TITLES = {
            "Overview", "Models", "Providers", "Context && Memory", "Inference",
            "Tool Compatibility", "Profiles", "Diagnostics", "Configuration", "CLEAN"
    };
    private static final String[] CLEAN_SCOPES = {
            "GLOBAL", "SETTINGS", "SESSIONS_CHATS", "PROJECTS", "REPOSITORIES", "EVO_MODELS"
    };

    private final EnrConfigClient client;
    private Display display;
    private Shell shell;
    private TabFolder tabFolder;
    private final Map<String, Composite> bodies = new LinkedHashMap<>();
    private JsonObject snapshot;
    private JsonObject working;
    private JsonObject clean;
    private JsonObject validation;
    private JsonObject diagnostics;
    private JsonObject status;
    private JsonObject negotiation;
    private String modelSelection;
    private String profileSelection;
    private Label dirtyLabel;
    private Label revisionLabel;
    private Label statusLabel;
    private String lastMessage = "Ready";
    private final List<String> pendingScreenshots = new ArrayList<>();
    private Path screenshotDir;
    private String cleanScope = "GLOBAL";
    private JsonObject cleanPreviewReport;
    private JsonObject cleanExecutionReport;
    private String cleanStatusMessage = "Preview is read-only; explicit confirmation is required before execution.";

    public EnrConfigurationApp(String baseUrl) {
        this.client = new EnrConfigClient(baseUrl);
    }

    public static void main(String[] args) {
        String base = System.getenv().getOrDefault("ENR_API_BASE", "http://127.0.0.1:28780");
        Path screenshotDir = null;
        for (int i = 0; i < args.length; i++) {
            if ("--api".equals(args[i]) && i + 1 < args.length) {
                base = args[++i];
            } else if ("--screenshots".equals(args[i]) && i + 1 < args.length) {
                screenshotDir = Path.of(args[++i]);
            } else if ("--token".equals(args[i]) && i + 1 < args.length) {
                System.setProperty("enr.rcp.token", args[++i]);
            }
        }
        EnrConfigurationApp app = new EnrConfigurationApp(base);
        String token = System.getProperty("enr.rcp.token", System.getenv().getOrDefault("ENR_API_TOKEN", ""));
        app.client.setAuthToken(token);
        app.screenshotDir = screenshotDir;
        app.run();
    }

    private void run() {
        display = new Display();
        shell = new Shell(display);
        shell.setText("ENR RCP Configuration");
        shell.setLayout(new GridLayout(1, false));
        shell.setSize(1400, 920);
        createMenuBar();
        createToolbar();
        createTabs();
        statusLabel = new Label(shell, SWT.BORDER);
        statusLabel.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        statusLabel.setText(lastMessage);
        load();
        shell.open();
        if (screenshotDir != null) {
            captureAllTabs();
            shell.close();
        }
        while (!shell.isDisposed()) {
            if (!display.readAndDispatch()) {
                display.sleep();
            }
        }
        display.dispose();
    }

    private void createMenuBar() {
        Menu bar = new Menu(shell, SWT.BAR);
        MenuItem cleanMenu = new MenuItem(bar, SWT.CASCADE);
        cleanMenu.setText("CLEAN");
        Menu dropdown = new Menu(shell, SWT.DROP_DOWN);
        cleanMenu.setMenu(dropdown);
        MenuItem previewItem = new MenuItem(dropdown, SWT.PUSH);
        previewItem.setText("Preview CLEAN (global)…");
        previewItem.addListener(SWT.Selection, e -> openCleanTab("GLOBAL"));
        MenuItem modelsItem = new MenuItem(dropdown, SWT.PUSH);
        modelsItem.setText("Preview CLEAN (EVO models)…");
        modelsItem.addListener(SWT.Selection, e -> openCleanTab("EVO_MODELS"));
        new MenuItem(dropdown, SWT.SEPARATOR);
        MenuItem manifestsItem = new MenuItem(dropdown, SWT.PUSH);
        manifestsItem.setText("Refresh CLEAN manifests");
        manifestsItem.addListener(SWT.Selection, e -> {
            openCleanTab(cleanScope);
        });
        shell.setMenuBar(bar);
    }

    private void createToolbar() {
        Composite bar = new Composite(shell, SWT.NONE);
        bar.setLayout(new GridLayout(9, false));
        bar.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        Label title = new Label(bar, SWT.NONE);
        title.setText("ENR Configuration (independent ENR-owned settings)");
        title.setFont(org.eclipse.jface.resource.JFaceResources.getFontRegistry()
                .getBold(org.eclipse.jface.resource.JFaceResources.DEFAULT_FONT));
        revisionLabel = new Label(bar, SWT.NONE);
        revisionLabel.setText("revision —");
        dirtyLabel = new Label(bar, SWT.NONE);
        dirtyLabel.setText("saved");
        Button validate = new Button(bar, SWT.PUSH);
        validate.setText("Validate");
        validate.addListener(SWT.Selection, e -> validateConfig());
        Button save = new Button(bar, SWT.PUSH);
        save.setText("Save && Apply");
        save.addListener(SWT.Selection, e -> saveConfig());
        Button reload = new Button(bar, SWT.PUSH);
        reload.setText("Reload");
        reload.addListener(SWT.Selection, e -> {
            if (isDirty() && !MessageDialog.openQuestion(shell, "Reload ENR configuration",
                    "Discard unsaved ENR configuration changes and reload from disk?")) {
                return;
            }
            load();
        });
        Button reset = new Button(bar, SWT.PUSH);
        reset.setText("Restore Defaults");
        reset.addListener(SWT.Selection, e -> resetDefaults());
        Button cleanButton = new Button(bar, SWT.PUSH);
        cleanButton.setText("CLEAN");
        cleanButton.addListener(SWT.Selection, e -> openCleanTab(cleanScope));
        Label spacer = new Label(bar, SWT.NONE);
        spacer.setLayoutData(new GridData(GridData.GRAB_HORIZONTAL | GridData.FILL_HORIZONTAL));
    }

    private void createTabs() {
        tabFolder = new TabFolder(shell, SWT.TOP);
        tabFolder.setLayoutData(new GridData(GridData.FILL_BOTH));
        for (int i = 0; i < TABS.length; i++) {
            TabItem item = new TabItem(tabFolder, SWT.NONE);
            item.setText(TAB_TITLES[i]);
            ScrolledComposite scroll = new ScrolledComposite(tabFolder, SWT.V_SCROLL | SWT.H_SCROLL);
            Composite body = new Composite(scroll, SWT.NONE);
            body.setLayout(new GridLayout(1, false));
            scroll.setContent(body);
            scroll.setExpandHorizontal(true);
            scroll.setExpandVertical(true);
            scroll.setMinSize(new Point(900, 600));
            item.setControl(scroll);
            bodies.put(TABS[i], body);
        }
        tabFolder.addListener(SWT.Selection, e -> renderSelectedTab());
    }

    private void load() {
        try {
            snapshot = client.snapshot();
            clean = stripDerived(snapshot);
            working = copy(clean);
            validation = snapshot.getObject("validation");
            diagnostics = snapshot.getObject("diagnostics");
            try { status = client.status(); } catch (Exception ignored) { status = null; }
            negotiation = null;
            lastMessage = "Loaded ENR configuration revision " + working.getLong("revision", 0);
            if (tabFolder != null && tabFolder.getItemCount() > 0 && tabFolder.getSelectionIndex() < 0) {
                tabFolder.setSelection(0);
            }
            renderSelectedTab();
        } catch (Exception e) {
            lastMessage = "Cannot load ENR configuration: " + e.getMessage();
            if (shell != null && !shell.isDisposed()) {
                MessageDialog.openError(shell, "ENR Configuration", lastMessage);
            }
        }
    }

    private static JsonObject stripDerived(JsonObject s) {
        JsonObject c = copy(s);
        for (String key : new String[]{"defaults", "effective", "diagnostics", "validation",
                "configDirectory", "configFile"}) {
            c.remove(key);
        }
        return c;
    }

    private static JsonObject copy(JsonValue v) {
        return Json.parseObject(Json.write(v == null ? new JsonObject() : v, false));
    }

    private boolean isDirty() {
        return working != null && clean != null
                && !Json.write(working, false).equals(Json.write(clean, false));
    }

    private void refreshToolbar() {
        if (revisionLabel == null || revisionLabel.isDisposed()) return;
        revisionLabel.setText("revision " + (working == null ? "—" : working.getLong("revision", 0)));
        dirtyLabel.setText(isDirty() ? "unsaved changes" : "saved");
        statusLabel.setText(lastMessage);
    }

    private void renderSelectedTab() {
        if (working == null || tabFolder == null) return;
        int idx = tabFolder.getSelectionIndex();
        if (idx < 0) idx = 0;
        String key = TABS[idx];
        Composite body = bodies.get(key);
        if (body == null) return;
        body.setRedraw(false);
        for (var child : body.getChildren()) child.dispose();
        switch (key) {
            case "overview" -> renderOverview(body);
            case "models" -> renderModels(body);
            case "providers" -> renderProviders(body);
            case "context" -> renderContext(body);
            case "inference" -> renderInference(body);
            case "tools" -> renderTools(body);
            case "profiles" -> renderProfiles(body);
            case "diagnostics" -> renderDiagnostics(body);
            case "configuration" -> renderConfiguration(body);
            case "clean" -> renderClean(body);
            default -> { }
        }
        body.layout(true, true);
        Composite parent = body.getParent();
        if (parent instanceof ScrolledComposite sc) {
            sc.setMinSize(body.computeSize(SWT.DEFAULT, SWT.DEFAULT));
        }
        body.setRedraw(true);
        refreshToolbar();
    }

    // ------------------------------------------------------------ recursive form

    private void renderForm(Composite parent, JsonObject object, List<Object> path) {
        for (var entry : object.entries()) {
            Object key = entry.getKey();
            JsonValue value = entry.getValue();
            List<Object> child = new ArrayList<>(path);
            child.add(key);
            if (value instanceof JsonObject obj) {
                Group group = new Group(parent, SWT.NONE);
                group.setText(human(String.valueOf(key)));
                group.setLayout(new GridLayout(1, false));
                group.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
                renderForm(group, obj, child);
            } else if (value instanceof JsonArray arr && isScalarArray(arr)) {
                addField(parent, String.valueOf(key), scalarArrayText(arr), child, "array");
            } else if (value instanceof JsonArray arr) {
                Group group = new Group(parent, SWT.NONE);
                group.setText(human(String.valueOf(key)) + " (items)");
                group.setLayout(new GridLayout(1, false));
                group.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
                for (int i = 0; i < arr.size(); i++) {
                    JsonValue item = arr.get(i);
                    List<Object> itemPath = new ArrayList<>(child);
                    itemPath.add(i);
                    if (item instanceof JsonObject obj) {
                        Group sub = new Group(group, SWT.NONE);
                        sub.setText("Item " + (i + 1));
                        sub.setLayout(new GridLayout(1, false));
                        sub.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
                        renderForm(sub, obj, itemPath);
                    } else {
                        addField(group, "Item " + (i + 1), item.toString(), itemPath, "scalar");
                    }
                }
            } else if (value == null) {
                addField(parent, String.valueOf(key), "", child, "string");
            } else if (value.type() == JsonValue.Type.BOOLEAN) {
                addField(parent, String.valueOf(key), String.valueOf(((ai.enr.core.json.JsonBoolean) value).value()), child, "boolean");
            } else if (value.type() == JsonValue.Type.NUMBER) {
                addField(parent, String.valueOf(key), Json.write(value, false), child, "number");
            } else {
                addField(parent, String.valueOf(key), ((ai.enr.core.json.JsonString) value).value(), child, "string");
            }
        }
    }

    private void addField(Composite parent, String key, String text, List<Object> path, String type) {
        Composite row = new Composite(parent, SWT.NONE);
        row.setLayout(new GridLayout(2, false));
        row.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        Label label = new Label(row, SWT.NONE);
        label.setText(human(key));
        GridData ld = new GridData();
        ld.widthHint = 260;
        label.setLayoutData(ld);
        if ("boolean".equals(type)) {
            Button box = new Button(row, SWT.CHECK);
            box.setSelection(Boolean.parseBoolean(text));
            box.addListener(SWT.Selection, e -> {
                setPath(working, path, box.getSelection());
                markDirty();
            });
        } else {
            Text input = new Text(row, SWT.BORDER);
            input.setText(text == null ? "" : text);
            input.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
            input.addListener(SWT.Modify, e -> {
                String v = input.getText();
                if ("number".equals(type)) {
                    try { setPath(working, path, Long.parseLong(v.trim())); }
                    catch (NumberFormatException nfe) {
                        try { setPath(working, path, Double.parseDouble(v.trim())); }
                        catch (NumberFormatException ignored) { setPath(working, path, 0); }
                    }
                } else if ("array".equals(type)) {
                    JsonArray arr = new JsonArray();
                    for (String part : v.split(",")) {
                        String s = part.trim();
                        if (!s.isEmpty()) arr.add(s);
                    }
                    setPath(working, path, arr);
                } else {
                    setPath(working, path, v);
                }
                markDirty();
            });
        }
        row.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
    }

    private static boolean isScalarArray(JsonArray arr) {
        for (JsonValue v : arr.items()) {
            if (v instanceof JsonObject || v instanceof JsonArray) return false;
        }
        return true;
    }
    private static String scalarArrayText(JsonArray arr) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < arr.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(Json.write(arr.get(i), false).replace("\"", ""));
        }
        return sb.toString();
    }
    private static String human(String key) {
        return key.replaceAll("([a-z0-9])([A-Z])", "$1 $2")
                .replace('_', ' ').replace('-', ' ')
                .substring(0, 1).toUpperCase() + key.replaceAll("([a-z0-9])([A-Z])", "$1 $2")
                .replace('_', ' ').replace('-', ' ').substring(1);
    }
    @SuppressWarnings("unchecked")
    private static Object getPath(JsonObject root, List<Object> path) {
        Object cur = root;
        for (Object p : path) {
            if (cur instanceof JsonObject o) {
                JsonValue v = o.get(String.valueOf(p));
                if (v instanceof JsonObject jo) cur = jo;
                else if (v instanceof JsonArray ja) cur = ja;
                else return v;
            } else if (cur instanceof JsonArray a) {
                return a.get((Integer) p);
            }
        }
        return cur;
    }
    private static void setPath(JsonObject root, List<Object> path, Object value) {
        Object cur = root;
        for (int i = 0; i < path.size() - 1; i++) {
            Object p = path.get(i);
            Object next = null;
            if (cur instanceof JsonObject o) {
                JsonValue existing = o.get(String.valueOf(p));
                next = existing != null ? existing : new JsonObject();
            } else if (cur instanceof JsonArray a) {
                next = a.get((Integer) p);
            }
            cur = next;
        }
        Object last = path.get(path.size() - 1);
        if (cur instanceof JsonObject o) {
            String key = String.valueOf(last);
            if (value instanceof JsonValue v) o.put(key, v);
            else if (value instanceof Boolean b) o.put(key, b);
            else if (value instanceof Long l) o.put(key, l.longValue());
            else if (value instanceof Integer n) o.put(key, n.intValue());
            else if (value instanceof Double d) o.put(key, d.doubleValue());
            else o.put(key, String.valueOf(value));
        }
    }

    private void markDirty() {
        refreshToolbar();
    }

    // ------------------------------------------------------------ tabs

    private void renderOverview(Composite parent) {
        Group runtime = group(parent, "Runtime");
        label(runtime, "Owner: ENR");
        label(runtime, "Config file: " + snapshot.getString("configFile", "—"));
        label(runtime, "Active profile: " + working.getString("activeProfile", "DEFAULT"));
        JsonObject rt = working.getObject("runtime");
        if (rt != null) {
            label(runtime, "Preferred backend: " + rt.getString("preferredBackend", "—"));
            label(runtime, "GPU allocation: " + rt.getString("gpuAllocationPolicy", "—"));
            label(runtime, "Resident model limit: " + rt.getInt("maxResidentModels", 0));
        }
        if (status != null) {
            label(runtime, "ENR running: " + status.getBoolean("running", false)
                    + " · loaded models: " + status.getInt("models_loaded", 0)
                    + " · sessions: " + status.getInt("sessions_active", 0));
        }
        Group hw = group(parent, "Hardware (actual runtime)");
        JsonObject h = diagnostics == null ? null : diagnostics.getObject("hardware");
        if (h != null) {
            label(hw, "Processors: " + h.getInt("processors", 0) + " · Max heap: " + h.getLong("maxHeapBytes", 0) + " B");
            if (h.getArray("devices") != null) {
                for (int i = 0; i < h.getArray("devices").size(); i++) {
                    JsonObject g = h.getArray("devices").getObject(i);
                    label(hw, g.getString("name", "device") + " · " + g.getString("type", "")
                            + " · total " + g.getLong("totalMemoryBytes", 0) + " B · free " + g.getLong("freeMemoryBytes", 0) + " B");
                }
            }
        }
        Group effective = group(parent, "Loaded model effective configuration");
        addEffectiveModelsTable(effective);
    }

    private void renderModels(Composite parent) {
        Group adoption = group(parent, "Ollama model adoption");
        label(adoption, "Adopt already downloaded models from a locally running Ollama installation into ENR-owned storage. "
                + "Discover → Unload Ollama → Import into ENR → Register → Validate → Delete from Ollama (MOVE) or retain Ollama (COPY_ONLY).");
        Button importOllama = new Button(adoption, SWT.PUSH);
        importOllama.setText("Import from Ollama…");
        importOllama.addListener(SWT.Selection, e -> openOllamaImportDialog());
        JsonObject profiles = working.getObject("models") == null ? null
                : working.getObject("models").getObject("profiles");
        if (profiles == null) { label(parent, "No model profiles."); return; }
        if (modelSelection == null || !profiles.has(modelSelection)) {
            modelSelection = profiles.entries().iterator().next().getKey();
        }
        Composite selBar = new Composite(parent, SWT.NONE);
        selBar.setLayout(new GridLayout(5, false));
        selBar.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        new Label(selBar, SWT.NONE).setText("Model profile");
        Combo combo = new Combo(selBar, SWT.READ_ONLY);
        for (var e : profiles.entries()) combo.add(e.getKey());
        combo.setText(modelSelection);
        combo.addListener(SWT.Selection, e -> { modelSelection = combo.getText(); renderSelectedTab(); });
        Button add = new Button(selBar, SWT.PUSH);
        add.setText("Add profile");
        add.addListener(SWT.Selection, e -> {
            String id = "model-" + System.currentTimeMillis();
            JsonObject base = profiles.getObject("default");
            profiles.put(id, base == null ? new JsonObject() : copy(base));
            modelSelection = id;
            markDirty();
            renderSelectedTab();
        });
        Button del = new Button(selBar, SWT.PUSH);
        del.setText("Delete profile");
        del.addListener(SWT.Selection, e -> {
            if ("default".equals(modelSelection)) return;
            JsonObject p = profiles.getObject(modelSelection);
            if (p != null) profiles.remove(modelSelection);
            modelSelection = null;
            markDirty();
            renderSelectedTab();
        });
        Group detail = group(parent, "Model profile: " + modelSelection);
        renderForm(detail, profiles.getObject(modelSelection), List.of("models", "profiles", modelSelection));
        Group loaded = group(parent, "Loaded model effective values");
        addEffectiveModelsTable(loaded);
    }


    // ------------------------------------------------------------ Ollama model adoption dialog

    private Shell openOllamaImportDialog() {
        return openOllamaImportDialog(null);
    }

    private Shell openOllamaImportDialog(String reportMigrationId) {
        Shell dialog = new Shell(shell, SWT.DIALOG_TRIM | SWT.RESIZE | SWT.APPLICATION_MODAL);
        dialog.setText("Import from Ollama — ENR");
        dialog.setLayout(new GridLayout(1, false));
        dialog.setBounds(0, 0, 1260, 780);
        Label header = new Label(dialog, SWT.NONE);
        header.setText("Import from Ollama: Discover → Unload Ollama → Import → Register → Validate → Delete (MOVE) / Retain (COPY_ONLY)");
        header.setFont(org.eclipse.jface.resource.JFaceResources.getFontRegistry()
                .getBold(org.eclipse.jface.resource.JFaceResources.DEFAULT_FONT));
        label(dialog, "Only the selected Ollama model is unloaded through /api/generate (keep_alive: 0). "
                + "Adapters, projectors and multi-component layouts are reported as UNSUPPORTED_MODEL_LAYOUT. "
                + "The original Ollama model is deleted only after ENR import, SHA-256, registration, compatibility, deterministic native inference and unload/VRAM checks pass in MOVE mode.");
        Label status = new Label(dialog, SWT.NONE);
        status.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        status.setText("Discovering Ollama models…");

        Table table = new Table(dialog, SWT.BORDER | SWT.FULL_SELECTION | SWT.SINGLE | SWT.V_SCROLL | SWT.H_SCROLL);
        table.setHeaderVisible(true);
        table.setLinesVisible(true);
        GridData tableData = new GridData(GridData.FILL_BOTH);
        tableData.heightHint = 230;
        table.setLayoutData(tableData);
        String[] cols = {"Model / tag", "Size", "Architecture", "Parameters", "Quantization", "Context", "Ollama state", "ENR registration", "Compatibility"};
        int[] widths = {210, 90, 100, 100, 100, 80, 100, 195, 220};
        for (int i = 0; i < cols.length; i++) {
            TableColumn col = new TableColumn(table, SWT.NONE);
            col.setText(cols[i]);
            col.setWidth(widths[i]);
        }

        Label modeLabel = new Label(dialog, SWT.NONE);
        modeLabel.setText("Deletion policy");
        Composite modeBar = new Composite(dialog, SWT.NONE);
        modeBar.setLayout(new GridLayout(2, false));
        modeBar.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        Button moveMode = new Button(modeBar, SWT.RADIO);
        moveMode.setText("MOVE_AFTER_VERIFICATION (default)");
        moveMode.setSelection(true);
        Button copyMode = new Button(modeBar, SWT.RADIO);
        copyMode.setText("COPY_ONLY (retain original Ollama model)");

        Label confirmation = new Label(dialog, SWT.WRAP);
        GridData confirmData = new GridData(GridData.FILL_HORIZONTAL);
        confirmData.widthHint = 1180;
        confirmation.setLayoutData(confirmData);

        Text output = new Text(dialog, SWT.BORDER | SWT.MULTI | SWT.V_SCROLL | SWT.H_SCROLL | SWT.READ_ONLY);
        GridData outData = new GridData(GridData.FILL_BOTH);
        outData.heightHint = 230;
        output.setLayoutData(outData);
        output.setText("Migration progress and final report will appear here.");

        boolean[] hasModels = {false};
        List<String[]> rowData = new ArrayList<>();
        try {
            JsonObject discovery = client.discoverOllamaModels();
            status.setText((discovery.getBoolean("available", false) ? "Connected to Ollama at " : "Ollama unavailable at ")
                    + discovery.getString("ollama_endpoint", "")
                    + " · preferred backend " + discovery.getString("preferred_backend", "")
                    + " · " + discovery.getArray("models").size() + " installed model(s)");
            JsonArray models = discovery.getArray("models");
            if (models != null) {
                for (int i = 0; i < models.size(); i++) {
                    JsonObject m = models.getObject(i);
                    if (m == null) continue;
                    JsonObject compat = m.getObject("compatibility");
                    String compatText = compat == null ? "—"
                            : compat.getBoolean("supported", false)
                            ? compat.getString("execution_class", "SUPPORTED")
                            : compat.getString("status", "UNSUPPORTED");
                    String enr = m.getBoolean("enr_registered", false)
                            ? "ENR: " + m.getString("enr_model_id", m.getString("id", ""))
                            : "Ollama only";
                    String param = m.getString("parameter_size", "");
                    if (param.isBlank() && m.has("parameter_count")) {
                        param = String.valueOf(m.getLong("parameter_count", 0));
                    }
                    String context = m.getLong("context_length", 0) > 0
                            ? String.valueOf(m.getLong("context_length", 0)) : "—";
                    TableItem item = new TableItem(table, SWT.NONE);
                    item.setText(new String[]{
                            m.getString("name", ""),
                            humanBytes(m.getLong("size_bytes", 0)),
                            m.getString("architecture", "—"),
                            param.isBlank() ? "—" : param,
                            m.getString("quantization", "—"),
                            context,
                            m.getString("ollama_state", m.getBoolean("running", false) ? "running" : "stopped"),
                            enr,
                            compatText
                    });
                    item.setData("migratable", m.getBoolean("migratable", false));
                    item.setData("reason", compat == null ? "" : compat.getString("reason", ""));
                    rowData.add(new String[]{m.getString("name", ""), humanBytes(m.getLong("size_bytes", 0)),
                            m.getString("ollama_state", "stopped"), compatText});
                    if (m.getBoolean("migratable", false) && !hasModels[0]) {
                        table.setSelection(item);
                        hasModels[0] = true;
                    }
                }
            }
        } catch (Exception e) {
            status.setText("Cannot discover Ollama models: " + e.getMessage());
        }

        Runnable updateConfirmation = () -> {
            int idx = table.getSelectionIndex();
            if (idx < 0 || table.getItem(idx).getData("migratable") == null
                    || !Boolean.TRUE.equals(table.getItem(idx).getData("migratable"))) {
                String reason = idx >= 0 && table.getItem(idx).getData("reason") != null
                        ? String.valueOf(table.getItem(idx).getData("reason")) : "";
                confirmation.setText("Select a migratable model. " + reason);
                return;
            }
            String model = table.getItem(idx).getText(0);
            boolean move = moveMode.getSelection();
            confirmation.setText("Confirmation: " + (move
                    ? "after successful ENR validation, delete the exact Ollama tag '" + model
                    + "' through Ollama /api/delete; other Ollama models and shared blobs remain managed by Ollama."
                    : "retain the original Ollama model '" + model
                    + "'; ENR performs import, registration and validation only."));
        };
        table.addListener(SWT.Selection, e -> updateConfirmation.run());
        moveMode.addListener(SWT.Selection, e -> updateConfirmation.run());
        copyMode.addListener(SWT.Selection, e -> updateConfirmation.run());
        updateConfirmation.run();

        Composite buttons = new Composite(dialog, SWT.NONE);
        buttons.setLayout(new GridLayout(3, false));
        buttons.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        Button start = new Button(buttons, SWT.PUSH);
        start.setText("Start migration");
        Button recover = new Button(buttons, SWT.PUSH);
        recover.setText("Recover interrupted");
        Button close = new Button(buttons, SWT.PUSH);
        close.setText("Close");
        close.addListener(SWT.Selection, e -> dialog.close());

        start.addListener(SWT.Selection, e -> {
            int idx = table.getSelectionIndex();
            if (idx < 0) {
                MessageDialog.openWarning(dialog, "Import from Ollama", "Select an Ollama model first.");
                return;
            }
            TableItem item = table.getItem(idx);
            if (!Boolean.TRUE.equals(item.getData("migratable"))) {
                MessageDialog.openError(dialog, "Import from Ollama",
                        "Selected model is not migratable: "
                                + (item.getData("reason") == null ? "see compatibility status" : item.getData("reason")));
                return;
            }
            String model = item.getText(0);
            String mode = moveMode.getSelection()
                    ? "MOVE_AFTER_VERIFICATION" : "COPY_ONLY";
            String confirm = "Start " + mode + " migration for '" + model + "'?\n\n"
                    + (moveMode.getSelection()
                    ? "ENR will unload only this Ollama model, copy and verify the GGUF artifact, register it, run compatibility and deterministic native inference validation, and delete the exact Ollama tag only after every validation step passes. Any failure preserves the original Ollama model."
                    : "ENR will import and validate the model but retain the original Ollama model.");
            if (!MessageDialog.openQuestion(dialog, "Confirm Ollama migration", confirm)) {
                return;
            }
            try {
                JsonObject entry = client.startOllamaMigration(model, mode);
                String id = entry.getString("id", "");
                output.setText(formatMigration(entry));
                status.setText("Migration started: " + id);
                pollMigration(dialog, id, output, status);
            } catch (Exception ex) {
                MessageDialog.openError(dialog, "Migration failed to start", ex.getMessage());
            }
        });
        recover.addListener(SWT.Selection, e -> {
            try {
                JsonObject list = client.ollamaMigrations();
                JsonArray arr = list.getArray("migrations");
                String recoverId = null;
                if (arr != null) {
                    for (int i = 0; i < arr.size(); i++) {
                        JsonObject m = arr.getObject(i);
                        if (m == null) continue;
                        String st = m.getString("state", "");
                        boolean terminal = "COMPLETED".equals(st) || st.startsWith("FAILED_");
                        if (!terminal || "ROLLBACK_REQUIRED".equals(st)) {
                            recoverId = m.getString("id", "");
                            break;
                        }
                    }
                }
                if (recoverId == null || recoverId.isBlank()) {
                    MessageDialog.openInformation(dialog, "Recover migration",
                            "No interrupted migration was found in the journal.");
                    return;
                }
                JsonObject entry = client.recoverOllamaMigration(recoverId);
                output.setText(formatMigration(entry));
                status.setText("Recovering migration " + recoverId);
                pollMigration(dialog, recoverId, output, status);
            } catch (Exception ex) {
                MessageDialog.openError(dialog, "Recover failed", ex.getMessage());
            }
        });

        if (reportMigrationId != null && !reportMigrationId.isBlank()) {
            try {
                JsonObject journal = client.ollamaMigration(reportMigrationId);
                output.setText(formatMigration(journal));
                status.setText("Migration report: " + journal.getString("state", "") + " · " + reportMigrationId);
            } catch (Exception e) {
                status.setText("Migration report unavailable: " + e.getMessage());
            }
        }
        dialog.open();
        dialog.moveAbove(null);
        dialog.forceActive();
        return dialog;
    }

    private void pollMigration(Shell dialog, String id, Text output, Label status) {
        if (dialog == null || dialog.isDisposed()) return;
        Thread.ofVirtual().start(() -> {
            try {
                JsonObject journal = client.ollamaMigration(id);
                dialog.getDisplay().asyncExec(() -> {
                    if (dialog.isDisposed()) return;
                    output.setText(formatMigration(journal));
                    String state = journal.getString("state", "");
                    boolean terminal = "COMPLETED".equals(state) || state.startsWith("FAILED_")
                            || "ROLLBACK_REQUIRED".equals(state);
                    status.setText((terminal ? "Migration finished: " : "Migration running: ") + state
                            + " · " + journal.getString("detail", ""));
                    if (!terminal) {
                        dialog.getDisplay().timerExec(500, () -> pollMigration(dialog, id, output, status));
                    }
                });
            } catch (Exception e) {
                dialog.getDisplay().asyncExec(() -> {
                    if (!dialog.isDisposed()) {
                        status.setText("Migration polling error: " + e.getMessage());
                    }
                });
            }
        });
    }

    private static String formatMigration(JsonObject j) {
        StringBuilder sb = new StringBuilder();
        sb.append("Migration ").append(j.getString("id", "")).append("  [")
                .append(j.getString("state", "")).append("]  mode=").append(j.getString("mode", "")).append('\n');
        sb.append("Ollama model: ").append(j.getString("ollama_model", "")).append('\n');
        if (!j.getString("detail", "").isBlank()) {
            sb.append("Detail: ").append(j.getString("detail", "")).append('\n');
        }
        if (!j.getString("error", "").isBlank()) {
            sb.append("Error: ").append(j.getString("error", "")).append('\n');
        }
        JsonArray history = j.getArray("history");
        if (history != null) {
            sb.append("Stages:\n");
            for (int i = 0; i < history.size(); i++) {
                JsonObject h = history.getObject(i);
                if (h != null) {
                    sb.append("  ").append(h.getString("state", "")).append(" — ")
                            .append(h.getString("detail", "")).append('\n');
                }
            }
        }
        JsonObject report = j.getObject("report");
        JsonObject compat = j.getObject("compatibility");
        JsonObject runtime = j.getObject("runtime_validation");
        sb.append("Final report:\n");
        sb.append("  ENR model id: ").append(j.getString("enr_model_id", "")).append('\n');
        sb.append("  ENR target: ").append(j.getString("enr_target_path", "")).append('\n');
        sb.append("  Source SHA-256: ").append(j.getString("source_sha256", "")).append('\n');
        sb.append("  Destination SHA-256: ").append(j.getString("destination_sha256", "")).append('\n');
        if (compat != null) {
            sb.append("  Compatibility: ").append(compat.getString("status", "")).append(" · ")
                    .append(compat.getString("execution_class", "")).append(" · ")
                    .append(compat.getString("reason", "")).append('\n');
        }
        if (runtime != null) {
            sb.append("  Runtime: passed=").append(runtime.getBoolean("passed", false))
                    .append(", backend=").append(runtime.getString("backend", ""))
                    .append(", execution=").append(runtime.getString("execution_path", ""))
                    .append(", tokens=").append(runtime.getLong("generated_tokens", 0))
                    .append(", VRAM reclaimed=").append(runtime.getBoolean("vram_reclaimed", false)).append('\n');
            if (!runtime.getString("error", "").isBlank()) {
                sb.append("  Runtime error: ").append(runtime.getString("error", "")).append('\n');
            }
        }
        if (report != null) {
            sb.append("  Ollama deleted: ").append(j.getBoolean("ollama_deleted", false))
                    .append(", retained: ").append(report.getBoolean("ollama_retained", false))
                    .append(", report: ").append(report.getString("note", "")).append('\n');
            JsonObject post = report.getObject("post_delete_enr_load");
            if (post != null) {
                sb.append("  Post-delete ENR load: passed=").append(post.getBoolean("passed", false))
                        .append(" backend=").append(post.getString("backend", "")).append('\n');
            }
        }
        JsonObject rollback = j.getObject("rollback");
        if (rollback != null && rollback.getBoolean("attempted", false)) {
            sb.append("  Rollback: performed=").append(rollback.getBoolean("performed", false))
                    .append(", removed ENR=").append(rollback.getBoolean("removed_enr_registration", false))
                    .append(", removed staged=").append(rollback.getBoolean("removed_staged_file", false))
                    .append(", error=").append(rollback.getString("error", "")).append('\n');
        }
        return sb.toString();
    }

    private static String humanBytes(long bytes) {
        if (bytes <= 0) return "—";
        String[] units = {"B", "KB", "MB", "GB", "TB"};
        double v = bytes;
        int u = 0;
        while (v >= 1024 && u < units.length - 1) {
            v /= 1024;
            u++;
        }
        return String.format(java.util.Locale.ROOT, u == 0 ? "%.0f %s" : "%.1f %s", v, units[u]);
    }

    private void renderProviders(Composite parent) {
        Group form = group(parent, "Providers (ENR-owned)");
        JsonObject providers = working.getObject("providers");
        if (providers != null) renderForm(form, providers, List.of("providers"));
        Button test = new Button(parent, SWT.PUSH);
        test.setText("Test provider connectivity");
        test.addListener(SWT.Selection, e -> testProviders());
    }

    private void testProviders() {
        StringBuilder result = new StringBuilder();
        try {
            JsonObject root = client.providers();
            JsonArray arr = root.getArray("providers");
            if (arr != null) {
                for (int i = 0; i < arr.size(); i++) {
                    JsonObject p = arr.getObject(i);
                    String id = p == null ? "" : p.getString("id", "");
                    if (id.isBlank()) continue;
                    try {
                        JsonObject r = client.testProvider(id);
                        result.append(id).append(": ").append(Json.write(r, false)).append("\n");
                    } catch (Exception ex) {
                        result.append(id).append(": FAILED ").append(ex.getMessage()).append("\n");
                    }
                }
            }
        } catch (Exception ex) {
            result.append("provider test failed: ").append(ex.getMessage());
        }
        lastMessage = result.toString().replace('\n', ' ');
        refreshToolbar();
        MessageDialog.openInformation(shell, "Provider connectivity", result.toString());
    }

    private void renderContext(Composite parent) {
        Group form = group(parent, "Context && memory policy");
        renderForm(form, working.getObject("context"), List.of("context"));
        Group test = group(parent, "Runtime negotiation preview (ENR decides allocation)");
        JsonObject profiles = working.getObject("models") == null ? null
                : working.getObject("models").getObject("profiles");
        Composite bar = new Composite(test, SWT.NONE);
        bar.setLayout(new GridLayout(7, false));
        new Label(bar, SWT.NONE).setText("Model");
        Combo combo = new Combo(bar, SWT.READ_ONLY);
        if (profiles != null) for (var e : profiles.entries()) combo.add(e.getKey());
        if (combo.getItemCount() > 0) combo.select(0);
        new Label(bar, SWT.NONE).setText("Requested context");
        Text ctx = new Text(bar, SWT.BORDER);
        ctx.setText(String.valueOf(working.getObject("context").getInt("defaultContextTokens", 32768)));
        ctx.setLayoutData(new GridData(100, SWT.DEFAULT));
        new Label(bar, SWT.NONE).setText("Reserved output");
        Text out = new Text(bar, SWT.BORDER);
        out.setText(String.valueOf(working.getObject("context").getInt("outputReservationTokens", 4096)));
        out.setLayoutData(new GridData(90, SWT.DEFAULT));
        Button go = new Button(bar, SWT.PUSH);
        go.setText("Negotiate");
        Text result = new Text(test, SWT.BORDER | SWT.MULTI | SWT.V_SCROLL | SWT.READ_ONLY);
        GridData rd = new GridData(GridData.FILL_HORIZONTAL);
        rd.heightHint = 150;
        result.setLayoutData(rd);
        go.addListener(SWT.Selection, e -> {
            try {
                JsonObject req = new JsonObject().put("model", combo.getText())
                        .put("requiredContext", Integer.parseInt(ctx.getText().trim()))
                        .put("reservedOutput", Integer.parseInt(out.getText().trim()))
                        .put("requiredCapabilities", new JsonArray().add("chat").add("tool_calling"));
                negotiation = client.negotiate(req);
                result.setText(Json.write(negotiation, true));
            } catch (Exception ex) {
                result.setText("Negotiation failed: " + ex.getMessage());
            }
        });
        if (negotiation != null) result.setText(Json.write(negotiation, true));
        Group loaded = group(parent, "Effective context of loaded models");
        addEffectiveModelsTable(loaded);
    }

    private void renderInference(Composite parent) {
        Group gen = group(parent, "Generation defaults");
        renderForm(gen, working.getObject("generation"), List.of("generation"));
        Group reason = group(parent, "Reasoning defaults");
        renderForm(reason, working.getObject("reasoning"), List.of("reasoning"));
    }

    private void renderTools(Composite parent) {
        Group form = group(parent, "Tool-call compatibility");
        renderForm(form, working.getObject("tools"), List.of("tools"));
        Group matrix = group(parent, "Model tool-call capability matrix");
        JsonObject profiles = working.getObject("models") == null ? null
                : working.getObject("models").getObject("profiles");
        List<String[]> rows = new ArrayList<>();
        if (profiles != null) {
            for (var e : profiles.entries()) {
                JsonObject p = (JsonObject) e.getValue();
                JsonObject tp = p.getObject("toolProtocol");
                JsonObject caps = p.getObject("contextCapabilities");
                rows.add(new String[]{e.getKey(), p.getString("architectureAdapter", "—"),
                        caps == null || caps.getBoolean("supportsToolCalling", true) ? "yes" : "no",
                        tp == null ? "—" : tp.getString("protocol", "—"),
                        tp == null || tp.getBoolean("nativeStructured", true) ? "yes" : "no"});
            }
        }
        addTable(matrix, new String[]{"Model", "Adapter", "Tool calling", "Protocol", "Native structured"}, rows);
    }

    private void renderProfiles(Composite parent) {
        JsonObject profiles = working.getObject("profiles");
        if (profiles == null) { label(parent, "No profiles."); return; }
        if (profileSelection == null || !profiles.has(profileSelection)) {
            profileSelection = working.getString("activeProfile", profiles.entries().iterator().next().getKey());
            if (!profiles.has(profileSelection)) profileSelection = profiles.entries().iterator().next().getKey();
        }
        Composite bar = new Composite(parent, SWT.NONE);
        bar.setLayout(new GridLayout(7, false));
        bar.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        new Label(bar, SWT.NONE).setText("Active profile");
        Combo active = new Combo(bar, SWT.READ_ONLY);
        for (var e : profiles.entries()) active.add(e.getKey());
        active.setText(working.getString("activeProfile", "DEFAULT"));
        active.addListener(SWT.Selection, e -> { working.put("activeProfile", active.getText()); markDirty(); });
        new Label(bar, SWT.NONE).setText("Edit profile");
        Combo edit = new Combo(bar, SWT.READ_ONLY);
        for (var e : profiles.entries()) edit.add(e.getKey());
        edit.setText(profileSelection);
        edit.addListener(SWT.Selection, e -> { profileSelection = edit.getText(); renderSelectedTab(); });
        Button add = new Button(bar, SWT.PUSH);
        add.setText("Add profile");
        add.addListener(SWT.Selection, e -> {
            String id = "PROFILE_" + System.currentTimeMillis();
            JsonObject p = new JsonObject();
            p.put("description", "");
            p.put("builtIn", false);
            p.put("overrides", new JsonObject());
            profiles.put(id, p);
            profileSelection = id;
            markDirty();
            renderSelectedTab();
        });
        Button del = new Button(bar, SWT.PUSH);
        del.setText("Delete profile");
        del.addListener(SWT.Selection, e -> {
            JsonObject p = profiles.getObject(profileSelection);
            if (p == null || p.getBoolean("builtIn", false)
                    || profileSelection.equals(working.getString("activeProfile", ""))) return;
            profiles.remove(profileSelection);
            profileSelection = null;
            markDirty();
            renderSelectedTab();
        });
        Group detail = group(parent, "Profile: " + profileSelection);
        renderForm(detail, profiles.getObject(profileSelection), List.of("profiles", profileSelection));
    }

    private void renderDiagnostics(Composite parent) {
        Group val = group(parent, "Validation");
        Text issues = new Text(val, SWT.BORDER | SWT.MULTI | SWT.V_SCROLL | SWT.READ_ONLY);
        issues.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        ((GridData) issues.getLayoutData()).heightHint = 120;
        issues.setText(validation == null ? "Not validated." : Json.write(validation, true));
        Group loaded = group(parent, "Effective loaded model runtime values");
        addEffectiveModelsTable(loaded);
        Group diag = group(parent, "Diagnostics snapshot");
        Text d = new Text(diag, SWT.BORDER | SWT.MULTI | SWT.V_SCROLL | SWT.READ_ONLY);
        d.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        ((GridData) d.getLayoutData()).heightHint = 240;
        d.setText(diagnostics == null ? "No diagnostics yet." : Json.write(diagnostics, true));
        Button refresh = new Button(parent, SWT.PUSH);
        refresh.setText("Refresh diagnostics");
        refresh.addListener(SWT.Selection, e -> {
            try {
                JsonObject res = client.diagnostics();
                diagnostics = res.getObject("diagnostics");
                validation = res.getObject("validation");
                lastMessage = "Diagnostics refreshed";
                renderSelectedTab();
            } catch (Exception ex) {
                lastMessage = "Diagnostics failed: " + ex.getMessage();
                refreshToolbar();
            }
        });
    }

    // ------------------------------------------------------------ CLEAN

    private void openCleanTab(String scope) {
        if (scope != null && !scope.isBlank()) {
            cleanScope = scope;
        }
        int index = -1;
        for (int i = 0; i < TABS.length; i++) {
            if ("clean".equals(TABS[i])) {
                index = i;
                break;
            }
        }
        if (tabFolder != null && !tabFolder.isDisposed() && index >= 0) {
            tabFolder.setSelection(index);
            renderSelectedTab();
        }
    }

    private void renderClean(Composite parent) {
        Group info = group(parent, "Unified CLEAN (preview → explicit confirm → execute → report)");
        label(info, "Preview is read-only and persisted as a manifest. Settings retention keeps the 10 newest entries per "
                + "sub-category (updatedAt/updated_at, fallback createdAt/created_at else 0). ENR-owned obsolete models "
                + "beyond retention are safely unloaded before deletion; active models are blocked; external, unowned "
                + "legacy and Ollama-managed models are preserved as EXCLUDE. Caches are cleaned in GLOBAL scope.");
        Composite bar = new Composite(parent, SWT.NONE);
        bar.setLayout(new GridLayout(5, false));
        bar.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        new Label(bar, SWT.NONE).setText("Scope");
        Combo scopeCombo = new Combo(bar, SWT.READ_ONLY);
        for (String s : CLEAN_SCOPES) {
            scopeCombo.add(s);
        }
        scopeCombo.setText(cleanScope);
        scopeCombo.addListener(SWT.Selection, e -> { cleanScope = scopeCombo.getText(); });
        Button preview = new Button(bar, SWT.PUSH);
        preview.setText("Preview CLEAN");
        preview.addListener(SWT.Selection, e -> previewClean());
        Button execute = new Button(bar, SWT.PUSH);
        execute.setText("Confirm && Execute CLEAN…");
        execute.setEnabled(cleanPreviewReport != null);
        execute.addListener(SWT.Selection, e -> executeCleanConfirmed());
        Button refresh = new Button(bar, SWT.PUSH);
        refresh.setText("Refresh manifests");
        refresh.addListener(SWT.Selection, e -> renderSelectedTab());
        label(parent, cleanStatusMessage);

        if (cleanPreviewReport != null) {
            JsonObject p = cleanPreviewReport;
            Group previewGroup = group(parent, "Preview — " + p.getString("scope", "")
                    + " · operationId " + p.getString("operationId", ""));
            label(previewGroup, "generatedAt: " + p.getString("generatedAt", "")
                    + " · settingsRetention: " + p.getInt("settingsRetention", 10)
                    + " · planHash: " + p.getString("planHash", ""));
            JsonArray categories = p.getArray("categories");
            List<String[]> summaryRows = new ArrayList<>();
            if (categories != null) {
                for (int i = 0; i < categories.size(); i++) {
                    JsonObject c = categories.getObject(i);
                    if (c == null) continue;
                    summaryRows.add(new String[]{c.getString("category", ""),
                            String.valueOf(c.getInt("found", 0)),
                            String.valueOf(c.getInt("retained", 0)),
                            String.valueOf(c.getInt("toDelete", 0)),
                            String.valueOf(c.getInt("blocked", 0)),
                            String.valueOf(c.getInt("excluded", 0))});
                }
            }
            addTable(previewGroup, new String[]{"Category", "Found", "Retained", "To delete",
                    "Blocked", "Excluded"}, summaryRows);

            Group detailGroup = group(parent, "Plan details — exact IDs, locations, sizes and reasons");
            List<String[]> detailRows = new ArrayList<>();
            if (categories != null) {
                for (int i = 0; i < categories.size(); i++) {
                    JsonObject c = categories.getObject(i);
                    if (c == null) continue;
                    JsonArray items = c.getArray("items");
                    if (items == null) continue;
                    for (int j = 0; j < items.size(); j++) {
                        JsonObject item = items.getObject(j);
                        if (item == null) continue;
                        detailRows.add(new String[]{
                                item.getString("category", ""),
                                item.getString("subCategory", ""),
                                item.getString("id", ""),
                                item.getString("location", ""),
                                String.valueOf(item.getLong("sizeBytes", 0)),
                                String.valueOf(item.getLong("updatedAtMillis", 0)),
                                item.getString("action", ""),
                                item.getString("reason", "")});
                    }
                }
            }
            addTable(detailGroup, new String[]{"Category", "Sub-category", "ID", "Location",
                    "Size (bytes)", "Updated (ms)", "Action", "Reason"}, detailRows);
        }

        if (cleanExecutionReport != null) {
            JsonObject r = cleanExecutionReport;
            Group reportGroup = group(parent, "Execution report — " + r.getString("status", ""));
            label(reportGroup, "operationId: " + r.getString("operationId", "")
                    + " · executedAt: " + r.getString("executedAt", "")
                    + " · manifestPath: " + r.getString("manifestPath", ""));
            List<String[]> resultRows = new ArrayList<>();
            JsonArray items = r.getArray("items");
            if (items != null) {
                for (int i = 0; i < items.size(); i++) {
                    JsonObject item = items.getObject(i);
                    if (item == null) continue;
                    resultRows.add(new String[]{
                            item.getString("category", ""),
                            item.getString("subCategory", ""),
                            item.getString("id", ""),
                            item.getString("location", ""),
                            item.getString("action", ""),
                            item.getString("result", ""),
                            item.getString("failureReason", "")});
                }
            }
            addTable(reportGroup, new String[]{"Category", "Sub-category", "ID", "Location",
                    "Action", "Result", "Failure reason"}, resultRows);
        }

        Group manifestsGroup = group(parent, "CLEAN manifests");
        List<String[]> manifestRows = new ArrayList<>();
        try {
            JsonObject manifests = client.cleanManifests();
            JsonArray arr = manifests.getArray("manifests");
            if (arr != null) {
                for (int i = 0; i < arr.size(); i++) {
                    JsonObject m = arr.getObject(i);
                    if (m == null) continue;
                    manifestRows.add(new String[]{m.getString("operationId", ""),
                            m.getString("timestamp", ""), m.getString("scope", ""),
                            m.getString("status", ""), m.getString("manifestPath", "")});
                }
            }
        } catch (Exception e) {
            label(manifestsGroup, "Manifests unavailable: " + e.getMessage());
        }
        if (!manifestRows.isEmpty()) {
            addTable(manifestsGroup, new String[]{"Operation ID", "Timestamp", "Scope", "Status",
                    "Path"}, manifestRows);
        }
    }

    private void previewClean() {
        try {
            cleanPreviewReport = client.cleanPreview(cleanScope);
            cleanExecutionReport = null;
            cleanStatusMessage = "Preview ready — nothing deleted. Review exact items, then Confirm && Execute.";
            lastMessage = "CLEAN preview ready (" + cleanPreviewReport.getString("operationId", "") + ")";
            renderSelectedTab();
        } catch (Exception e) {
            cleanStatusMessage = "Preview failed: " + e.getMessage();
            lastMessage = cleanStatusMessage;
            renderSelectedTab();
        }
    }

    private void executeCleanConfirmed() {
        if (cleanPreviewReport == null) {
            return;
        }
        String operationId = cleanPreviewReport.getString("operationId", "");
        String scope = cleanPreviewReport.getString("scope", cleanScope);
        int retained = 0;
        int toDelete = 0;
        int blocked = 0;
        int excluded = 0;
        JsonArray categories = cleanPreviewReport.getArray("categories");
        if (categories != null) {
            for (int i = 0; i < categories.size(); i++) {
                JsonObject c = categories.getObject(i);
                if (c == null) continue;
                retained += c.getInt("retained", 0);
                toDelete += c.getInt("toDelete", 0);
                blocked += c.getInt("blocked", 0);
                excluded += c.getInt("excluded", 0);
            }
        }
        String confirmText = "Execute CLEAN operation " + operationId + " (" + scope + ")?\n\n"
                + "Retained: " + retained + ", to delete: " + toDelete
                + ", blocked: " + blocked + ", excluded: " + excluded + "\n\n"
                + "Deletions are applied after live re-planning. Active resources and external/unowned/Ollama "
                + "models are preserved unless FORCE DELETE is chosen. Continue?";
        if (!MessageDialog.openQuestion(shell, "Confirm CLEAN execution", confirmText)) {
            return;
        }
        boolean force = false;
        if (blocked > 0) {
            force = MessageDialog.openQuestion(shell, "CLEAN blocked items",
                    blocked + " blocked item(s) are active/protected and retained by default.\n\n"
                            + "FORCE DELETE blocked ENR-owned runtime sessions/obsolete models/temp files?\n"
                            + "External/unowned/Ollama models and symlinks remain protected.");
        }
        final boolean forceDelete = force;
        try {
            cleanExecutionReport = client.cleanExecute(operationId, scope, true, forceDelete);
            cleanPreviewReport = null;
            cleanStatusMessage = "CLEAN " + cleanExecutionReport.getString("status", "")
                    + " — manifest " + cleanExecutionReport.getString("manifestPath", "");
            lastMessage = cleanStatusMessage;
            renderSelectedTab();
        } catch (Exception e) {
            cleanStatusMessage = "CLEAN execute failed: " + e.getMessage();
            lastMessage = cleanStatusMessage;
            MessageDialog.openError(shell, "CLEAN failed", e.getMessage());
            renderSelectedTab();
        }
    }

    private void renderConfiguration(Composite parent) {
        Group info = group(parent, "ENR-owned persistence");
        label(info, "Config directory: " + snapshot.getString("configDirectory", "—"));
        label(info, "Config file: " + snapshot.getString("configFile", "—"));
        label(info, "Owner: ENR · schemaVersion " + working.getInt("schemaVersion", 0)
                + " · revision " + working.getLong("revision", 0));
        label(info, "Atomic save, automatic backups, rollback, import/export and defaults restore.");
        Composite actions = new Composite(parent, SWT.NONE);
        actions.setLayout(new GridLayout(3, false));
        Button export = new Button(actions, SWT.PUSH);
        export.setText("Export JSON…");
        export.addListener(SWT.Selection, e -> exportConfig());
        Button imp = new Button(actions, SWT.PUSH);
        imp.setText("Import JSON…");
        imp.addListener(SWT.Selection, e -> importConfig());
        Button reset = new Button(actions, SWT.PUSH);
        reset.setText("Restore Defaults");
        reset.addListener(SWT.Selection, e -> resetDefaults());
        Group backups = group(parent, "Backups and rollback");
        JsonArray arr = snapshot.getObject("diagnostics") == null ? null
                : snapshot.getObject("diagnostics").getArray("backups");
        Combo backupCombo = new Combo(backups, SWT.READ_ONLY);
        backupCombo.setLayoutData(new GridData(GridData.FILL_HORIZONTAL));
        if (arr != null) {
            for (int i = 0; i < arr.size(); i++) {
                JsonObject b = arr.getObject(i);
                backupCombo.add(b == null ? "" : b.getString("id", ""));
            }
        }
        Button rollback = new Button(backups, SWT.PUSH);
        rollback.setText("Rollback selected backup");
        rollback.addListener(SWT.Selection, e -> {
            String id = backupCombo.getText();
            if (id.isBlank()) return;
            try {
                client.rollback(id);
                lastMessage = "Rolled back to " + id;
                load();
            } catch (Exception ex) {
                lastMessage = "Rollback failed: " + ex.getMessage();
                refreshToolbar();
            }
        });
    }

    private void exportConfig() {
        try {
            JsonObject exp = client.exportConfiguration();
            FileDialog dlg = new FileDialog(shell, SWT.SAVE);
            dlg.setFileName("enr-config-export.json");
            String file = dlg.open();
            if (file == null) return;
            Files.writeString(Path.of(file), Json.write(exp, true), StandardCharsets.UTF_8);
            lastMessage = "Exported ENR configuration to " + file;
            refreshToolbar();
        } catch (Exception e) {
            MessageDialog.openError(shell, "Export failed", e.getMessage());
        }
    }

    private void importConfig() {
        try {
            FileDialog dlg = new FileDialog(shell, SWT.OPEN);
            dlg.setFilterExtensions(new String[]{"*.json"});
            String file = dlg.open();
            if (file == null) return;
            JsonObject imported = Json.parseObject(Files.readString(Path.of(file), StandardCharsets.UTF_8));
            for (String key : new String[]{"exportedAt", "exportMetadata", "defaults", "effective",
                    "diagnostics", "validation", "configDirectory", "configFile"}) {
                imported.remove(key);
            }
            JsonObject res = client.importConfiguration(imported,
                    working.getLong("revision", 1));
            if (res.getBoolean("saved", false)) {
                lastMessage = "Imported configuration revision " + res.getLong("revision", 0);
                load();
            } else {
                validation = res.getObject("validation");
                lastMessage = "Import validation failed";
                renderSelectedTab();
            }
        } catch (Exception e) {
            MessageDialog.openError(shell, "Import failed", e.getMessage());
        }
    }

    // ------------------------------------------------------------ helpers

    private Group group(Composite parent, String title) {
        Group g = new Group(parent, SWT.NONE);
        g.setText(title);
        GridLayout gl = new GridLayout(1, false);
        g.setLayout(gl);
        GridData gd = new GridData(GridData.FILL_HORIZONTAL);
        g.setLayoutData(gd);
        return g;
    }

    private Label label(Composite parent, String text) {
        Label l = new Label(parent, SWT.WRAP);
        l.setText(text);
        GridData gd = new GridData(GridData.FILL_HORIZONTAL);
        gd.widthHint = 900;
        l.setLayoutData(gd);
        return l;
    }

    private void addEffectiveModelsTable(Composite parent) {
        JsonArray models = diagnostics == null ? null : diagnostics.getArray("effectiveModels");
        List<String[]> rows = new ArrayList<>();
        if (models != null) {
            for (int i = 0; i < models.size(); i++) {
                JsonObject m = models.getObject(i);
                if (m == null) continue;
                rows.add(new String[]{m.getString("model", ""), m.getString("status", ""),
                        String.valueOf(m.getInt("requestedContext", 0)),
                        String.valueOf(m.getInt("effectiveContext", 0)),
                        String.valueOf(m.getInt("outputReservation", 0)),
                        String.valueOf(m.getInt("availableInputContext", 0)),
                        String.valueOf(m.getInt("maxContext", 0)),
                        m.getString("gpuAllocation", ""), m.getString("reason", "")});
            }
        }
        if (rows.isEmpty()) {
            label(parent, "No models loaded. Use Context && Memory negotiation preview for effective values.");
        } else {
            addTable(parent, new String[]{"Model", "Status", "Requested", "Effective",
                    "Output reserve", "Available input", "Max", "GPU", "Reason"}, rows);
        }
    }

    private void addTable(Composite parent, String[] headers, List<String[]> rows) {
        Table table = new Table(parent, SWT.BORDER | SWT.FULL_SELECTION | SWT.V_SCROLL | SWT.H_SCROLL);
        table.setHeaderVisible(true);
        table.setLinesVisible(true);
        for (String h : headers) {
            TableColumn col = new TableColumn(table, SWT.NONE);
            col.setText(h);
            col.setWidth(130);
        }
        for (String[] row : rows) {
            TableItem item = new TableItem(table, SWT.NONE);
            item.setText(row);
        }
        GridData gd = new GridData(GridData.FILL_HORIZONTAL);
        gd.heightHint = Math.min(260, 28 + rows.size() * 22);
        table.setLayoutData(gd);
        Menu contextMenu = new Menu(table);
        MenuItem cleanItem = new MenuItem(contextMenu, SWT.PUSH);
        cleanItem.setText("CLEAN (preview)…");
        cleanItem.addListener(SWT.Selection, e -> openCleanTab("GLOBAL"));
        table.setMenu(contextMenu);
    }

    // ------------------------------------------------------------ operations

    private void validateConfig() {
        try {
            validation = client.validate(working);
            lastMessage = validation.getBoolean("valid", false) ? "Validation passed"
                    : "Validation failed (" + validation.getInt("errorCount", 0) + " errors)";
            renderSelectedTab();
        } catch (Exception e) {
            lastMessage = "Validation failed: " + e.getMessage();
            refreshToolbar();
        }
    }

    private void saveConfig() {
        try {
            JsonObject res = client.save(working, clean.getLong("revision", 1));
            if (!res.getBoolean("saved", false)) {
                validation = res.getObject("validation");
                lastMessage = "Not saved: validation failed";
                renderSelectedTab();
                return;
            }
            JsonObject life = res.getObject("lifecycle");
            lastMessage = "Saved revision " + res.getLong("revision", 0) + " — "
                    + (life == null ? "saved" : life.getString("message", "saved"))
                    + (life != null && life.getBoolean("requiresModelReload", false) ? " · model reload required" : "")
                    + (life != null && life.getBoolean("requiresServiceRestart", false) ? " · service restart required" : "");
            snapshot = res.getObject("configuration");
            clean = stripDerived(snapshot);
            working = copy(clean);
            validation = snapshot.getObject("validation");
            diagnostics = snapshot.getObject("diagnostics");
            renderSelectedTab();
        } catch (Exception e) {
            lastMessage = "Save failed: " + e.getMessage();
            refreshToolbar();
            MessageDialog.openError(shell, "Save failed", e.getMessage());
        }
    }

    private void resetDefaults() {
        if (!MessageDialog.openQuestion(shell, "Restore ENR defaults",
                "Restore built-in ENR DEFAULT configuration? A backup of the current configuration is created first.")) {
            return;
        }
        try {
            JsonObject res = client.reset(clean.getLong("revision", 1));
            snapshot = res.getObject("configuration");
            clean = stripDerived(snapshot);
            working = copy(clean);
            validation = snapshot.getObject("validation");
            diagnostics = snapshot.getObject("diagnostics");
            lastMessage = "Built-in ENR defaults restored (revision " + res.getLong("revision", 0) + ")";
            renderSelectedTab();
        } catch (Exception e) {
            lastMessage = "Reset failed: " + e.getMessage();
            refreshToolbar();
        }
    }

    // ------------------------------------------------------------ screenshots

    private void captureAllTabs() {
        try {
            Files.createDirectories(screenshotDir);
            shell.moveAbove(null);
            shell.setBounds(0, 0, 1400, 920);
            shell.forceActive();
            pump(400);
            for (int i = 0; i < TABS.length; i++) {
                tabFolder.setSelection(i);
                renderSelectedTab();
                pump(350);
                captureShell(screenshotDir.resolve("enr-rcp-" + String.format("%02d", i + 1) + "-" + TABS[i] + ".png"));
                if (i == 1) {
                    Shell dialog = openOllamaImportDialog();
                    pump(400);
                    captureShell(dialog, screenshotDir.resolve("enr-rcp-02b-ollama-import.png"));
                    dialog.close();
                    pump(120);
                    String latestMigration = null;
                    try {
                        JsonObject migrations = client.ollamaMigrations();
                        JsonArray arr = migrations.getArray("migrations");
                        if (arr != null) {
                            for (int mi = 0; mi < arr.size(); mi++) {
                                JsonObject entry = arr.getObject(mi);
                                if (entry == null) continue;
                                if ("COMPLETED".equals(entry.getString("state", ""))
                                        && "MOVE_AFTER_VERIFICATION".equals(entry.getString("mode", ""))) {
                                    latestMigration = entry.getString("id", "");
                                    break;
                                }
                                if ((latestMigration == null || latestMigration.isBlank())
                                        && !entry.getString("id", "").isBlank()) {
                                    latestMigration = entry.getString("id", "");
                                }
                            }
                        }
                    } catch (Exception ignored) {
                        // report screenshot is optional
                    }
                    if (latestMigration != null && !latestMigration.isBlank()) {
                        Shell report = openOllamaImportDialog(latestMigration);
                        pump(400);
                        captureShell(report, screenshotDir.resolve("enr-rcp-02c-ollama-migration-report.png"));
                        report.close();
                        pump(120);
                    }
                }
            }
            lastMessage = "Captured " + TABS.length + " RCP configuration tab screenshots";
            refreshToolbar();
        } catch (Exception e) {
            lastMessage = "Screenshot capture failed: " + e.getMessage();
        }
    }

    private void pump(long millis) {
        long end = System.currentTimeMillis() + millis;
        while (System.currentTimeMillis() < end) {
            if (!display.readAndDispatch()) {
                try { Thread.sleep(15); } catch (InterruptedException e) { Thread.currentThread().interrupt(); return; }
            }
        }
    }

    private void captureShell(Path out) {
        captureShell(shell, out);
    }

    private void captureShell(Shell target, Path out) {
        if (target == null || target.isDisposed()) return;
        Rectangle bounds = target.getBounds();
        Image image = new Image(display, bounds.width, bounds.height);
        GC gc = new GC(image);
        try {
            target.print(gc);
            ImageLoader loader = new ImageLoader();
            loader.data = new org.eclipse.swt.graphics.ImageData[]{image.getImageData()};
            loader.save(out.toString(), SWT.IMAGE_PNG);
        } finally {
            gc.dispose();
            image.dispose();
        }
    }
}
