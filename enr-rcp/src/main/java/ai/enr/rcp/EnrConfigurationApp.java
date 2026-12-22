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
            "tools", "profiles", "diagnostics", "configuration"
    };
    private static final String[] TAB_TITLES = {
            "Overview", "Models", "Providers", "Context && Memory", "Inference",
            "Tool Compatibility", "Profiles", "Diagnostics", "Configuration"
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

    private void createToolbar() {
        Composite bar = new Composite(shell, SWT.NONE);
        bar.setLayout(new GridLayout(8, false));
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
        Rectangle bounds = shell.getBounds();
        Image image = new Image(display, bounds.width, bounds.height);
        GC gc = new GC(image);
        try {
            shell.print(gc);
            ImageLoader loader = new ImageLoader();
            loader.data = new org.eclipse.swt.graphics.ImageData[]{image.getImageData()};
            loader.save(out.toString(), SWT.IMAGE_PNG);
        } finally {
            gc.dispose();
            image.dispose();
        }
    }
}
