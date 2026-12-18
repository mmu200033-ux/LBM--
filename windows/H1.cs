using System;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

[assembly: AssemblyTitle("H1 催化层三场演化")]
[assembly: AssemblyProduct("PEMFC LBM · H1 Replay")]
[assembly: AssemblyDescription("200³ · 244 snapshots · Offline 3D viewer")]
[assembly: AssemblyVersion("4.0.0.0")]
[assembly: AssemblyFileVersion("4.0.0.0")]

internal static class Program {
    internal static readonly string Home = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "LBM-H1-Replay");
    internal static bool Testing;
    internal static Stream Resource(string name) {
        var s = Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
        if (s == null) throw new InvalidDataException("资源不完整：" + name);
        return s;
    }
    internal static void Log(string s) {
        if (Testing) File.AppendAllText("H1-test.log", s + Environment.NewLine, Encoding.UTF8);
    }
    internal static void Error(Exception e) {
        Environment.ExitCode = 1;
        if (Testing) Log(e.ToString());
        else MessageBox.Show("无法载入三维工作台。请确认文件完整、Windows 已安装最新的 Microsoft Edge WebView2 运行时。\n\n"
            + e.GetBaseException().Message, "H1 · 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
    static string LoaderFolder() {
        // WebView2 requires its native loader on disk. Keep the 3D data in the EXE.
        string dir = Path.Combine(Home, "WebView2-1.0.4022.49-x64");
        Directory.CreateDirectory(dir);
        string dest = Path.Combine(dir, "WebView2Loader.dll");
        byte[] dll;
        using (var s = Resource("WebView2Loader.dll"))
        using (var reader = new BinaryReader(s)) dll = reader.ReadBytes(checked((int)s.Length));
        if (!File.Exists(dest)) {
            var staging = Path.Combine(dir, Guid.NewGuid().ToString("N") + ".tmp");
            try {
                File.WriteAllBytes(staging, dll);
                try { File.Move(staging, dest); }
                catch (IOException) { if (!File.Exists(dest)) throw; }
            } finally { if (File.Exists(staging)) File.Delete(staging); }
        }
        if (!System.Linq.Enumerable.SequenceEqual(dll, File.ReadAllBytes(dest)))
            throw new InvalidDataException("WebView2 加载器校验失败：" + dest);
        return dir;
    }
    [STAThread]
    static void Main(string[] args) {
        Testing = Array.IndexOf(args, "--self-test") >= 0;
        try {
            if (Testing) File.WriteAllText("H1-test.log", "H1 desktop self-test\n", Encoding.UTF8);
            AppDomain.CurrentDomain.AssemblyResolve += delegate(object sender, ResolveEventArgs evt) {
                string id = new AssemblyName(evt.Name).Name;
                if (id != "Microsoft.Web.WebView2.Core" && id != "Microsoft.Web.WebView2.WinForms") return null;
                using (var s = Resource(id+".dll"))
                using (var r = new BinaryReader(s)) return Assembly.Load(r.ReadBytes(checked((int)s.Length)));
            };
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.SetUnhandledExceptionMode(UnhandledExceptionMode.ThrowException);
            Run(LoaderFolder());
        } catch (Exception e) { Error(e); }
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Run(string dir) {
        CoreWebView2Environment.SetLoaderDllFolderPath(dir);
        using (var window = new Viewer()) Application.Run(window);
    }
}

internal sealed class Viewer : Form {
    const string Host = "https://h1.invalid/";
    const string Page = Host + "index.html";
    readonly ZipArchive data = new ZipArchive(Program.Resource("data.zip"), ZipArchiveMode.Read);
    readonly ZipArchive ui = new ZipArchive(Program.Resource("viewer.zip"), ZipArchiveMode.Read);
    readonly WebView2 view = new WebView2();
    CoreWebView2 core;
    int served;
    readonly Label wait = new Label {
        Text = "正在载入 H1 催化层三场演化…", TextAlign = ContentAlignment.MiddleCenter,
        Dock = DockStyle.Fill, ForeColor = Color.FromArgb(17,92,95),
        Font = new Font("Microsoft YaHei UI", 14f, FontStyle.Bold)
    };
    internal Viewer() {
        Text = "H1 催化层三场演化   ·   0 — 765.1 万步   |   PEMFC LBM V4";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        BackColor = Color.FromArgb(241,243,245);
        AutoScaleMode = AutoScaleMode.Dpi;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(1480,920);
        MinimumSize = new Size(640,480);
        if (Program.Testing) {
            ShowInTaskbar = false;
            Opacity = 0;
            StartPosition = FormStartPosition.Manual;
            Location = new Point(-2500,0);
        } else WindowState = FormWindowState.Maximized;
        view.Dock = DockStyle.Fill;
        Controls.Add(view);
        Controls.Add(wait);
        wait.BringToFront();
        Shown += Init;
    }
    static string ContentType(string path) {
        switch (Path.GetExtension(path)) {
            case ".html": return "text/html; charset=utf-8";
            case ".js": return "text/javascript; charset=utf-8";
            case ".css": return "text/css; charset=utf-8";
            case ".json": return "application/json";
            case ".txt": return "text/plain; charset=utf-8";
            default: return "application/octet-stream";
        }
    }
    void ResourceRequested(object sender, CoreWebView2WebResourceRequestedEventArgs args) {
        // No network service or host file access: only known paths in the two resources.
        string url = args.Request.Uri;
        string path = url.StartsWith(Host, StringComparison.Ordinal) ? url.Substring(Host.Length) : "";
        bool isData = path.StartsWith("data/", StringComparison.Ordinal);
        ZipArchiveEntry entry = null;
        if (args.Request.Method == "GET" && path.Length != 0 && !path.Contains(".."))
            entry = isData ? data.GetEntry(path.Substring(5)) : ui.GetEntry(path);
        if (entry == null) {
            Program.Log("Blocked: " + url);
            args.Response = core.Environment.CreateWebResourceResponse(null,404,"Not Found","Cache-Control: no-store");
            return;
        }
        var stream = new MemoryStream(checked((int)entry.Length));
        using (var file = entry.Open()) file.CopyTo(stream);
        stream.Position = 0;
        string headers = "Content-Type: " + ContentType(path) + "\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff";
        args.Response = core.Environment.CreateWebResourceResponse(stream,200,"OK",headers);
        if (isData) ++served;
    }
    async void Init(object sender, EventArgs e) {
        try {
            var env = await CoreWebView2Environment.CreateAsync(null, Path.Combine(Program.Home, "Profile"));
            if (IsDisposed) return;
            await view.EnsureCoreWebView2Async(env);
            if (IsDisposed) return;
            core = view.CoreWebView2;
            Program.Log("WebView2: " + env.BrowserVersionString);
            core.Settings.AreDevToolsEnabled = false;
            core.Settings.AreDefaultContextMenusEnabled = false;
            core.Settings.IsStatusBarEnabled = false;
            core.Settings.AreHostObjectsAllowed = false;
            core.Settings.IsWebMessageEnabled = false;
            core.Settings.IsPasswordAutosaveEnabled = false;
            core.Settings.IsGeneralAutofillEnabled = false;
            core.NavigationStarting += (s, a) => { if (a.Uri != Page) a.Cancel = true; };
            core.NewWindowRequested += (s, a) => { a.Handled = true; };
            core.PermissionRequested += (s, a) => { a.State = CoreWebView2PermissionState.Deny; };
            core.AddWebResourceRequestedFilter("*", CoreWebView2WebResourceContext.All, CoreWebView2WebResourceRequestSourceKinds.All);
            core.WebResourceRequested += ResourceRequested;
            core.NavigationCompleted += (s,a) => {
                wait.Visible = false;
                if (!a.IsSuccess) {
                    wait.Text = "工作台加载失败：" + a.WebErrorStatus;
                    wait.Visible = true;
                }
            };
            if (Program.Testing) {
                await core.AddScriptToExecuteOnDocumentCreatedAsync(
                    "window.testErrors=[];window.addEventListener('error',e=>testErrors.push(String(e.message)));"+
                    "window.addEventListener('unhandledrejection',e=>testErrors.push(String(e.reason)));");
            }
            core.Navigate(Page);
            if (Program.Testing) await SelfTest();
        } catch (Exception ex) {
            if (!IsDisposed) { Program.Error(ex); Close(); }
        }
    }
    async Task Expect(string expr) {
        for (int i=0; i<240; ++i) {
            await Task.Delay(100);
            if (await core.ExecuteScriptAsync("Boolean("+expr+")") == "true") {
                Program.Log("PASS " + expr);
                return;
            }
            if (await core.ExecuteScriptAsync("document.body?.dataset.ready==='error'||!!window.testErrors?.length")=="true") break;
        }
        var detail = await core.ExecuteScriptAsync(
            "[document.body?.dataset,document.querySelector('#loading')?.textContent,window.testErrors]");
        throw new Exception("Self-test: "+expr+" "+detail);
    }
    async Task Click(string sel) {
        var ok = await core.ExecuteScriptAsync("(()=>{document.querySelector('"+sel+"').click();return true})()");
        if (ok!="true") throw new Exception(sel);
    }
    async Task SelfTest() {
        const string ready = "document.body.dataset.";
        await Expect(ready+"ready==='true' && "+ready+"step==='0' && document.querySelector('#rng-frame').max==='243'");
        await Click("#btn-play");
        await Expect("Number("+ready+"step)>0");
        await Click("#btn-play");
        await Click("[data-mark=\"4300000\"]");
        await Expect(ready+"source==='join'");
        await Click("#prev-frame");
        await Expect(ready+"step==='4250000'");
        await Click("#next-frame");
        await Expect(ready+"step==='4300000'");
        await Click("#next-frame");
        await Expect(ready+"step==='4350000'");
        await core.ExecuteScriptAsync("(()=>{const r=document.getElementById('rng-frame');r.value=235;r.dispatchEvent(new Event('input'))})()");
        await Expect(ready+"step==='7250000'");
        await Click("#next-frame");
        await Expect(ready+"step==='7350000'");
        await Click("[data-mark=\"7651000\"]");
        await Expect(ready+"step==='7651000' && document.querySelector('#residuals').innerText.includes('0.4028%')");
        await Click("button[data-mode=\"mat\"]");
        await Expect(ready+"mode==='mat'");
        await Click("#chk-slice");
        await Click("#back");
        await Expect(ready+"mode==='value' && document.getElementById('chk-slice').checked");
        foreach (string bits in new []{"0100","0010","0001"}) await Click("[data-preset=\""+bits+"\"]");
        await Click("#btn-reset");
        await Click("button[data-mode=\"delta\"]");
        await Expect(ready+"mode==='delta'");
        await Click("[data-line=\"flux\"]");
        await Click("button[data-mode=\"value\"]");
        await Click("[data-line=\"res\"]");
        await Expect(ready+"mode==='value' && "+ready+"step==='7651000' && !window.testErrors.length");
        await Task.Delay(500);
        using (var file = File.Create("H1-test.png"))
            await core.CapturePreviewAsync(CoreWebView2CapturePreviewImageFormat.Png,file);
        Program.Log("OK: " + served + " archive reads");
        Close();
    }
    protected override void Dispose(bool disposing) {
        if (disposing) {
            if (core!=null && !view.IsDisposed) core.WebResourceRequested -= ResourceRequested;
            view.Dispose();
            ui.Dispose();
            data.Dispose();
        }
        base.Dispose(disposing);
    }
}
