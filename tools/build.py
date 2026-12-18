"""Compile the single-file Windows x64 edition with .NET Framework csc (no SDK install)."""
import hashlib
import os
from pathlib import Path
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT/'build'
VERSION = '1.0.4022.49'
SDK = BUILD/'webview2.nupkg'
SDK_HASH = 'ee9de67e5bb9ef3a96c5689b2efc8188e2df160a0e79234c0404243782fde5fb'
DATA_HASH = 'a50945f572160786af5aaf2b487f08663d0048fe8de1fc38af65bc1fc66c12ac'

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def build():
    if not (BUILD/'data.zip').exists():
        raise SystemExit('Read README: recover the data with tools/frames.py --exe first.')
    if digest(BUILD/'data.zip')!=DATA_HASH:
        raise SystemExit('Data SHA-256 mismatch. Use the v4.0.0 data or verify your own build before repinning.')
    if not SDK.exists():
        url=f'https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/{VERSION}/microsoft.web.webview2.{VERSION}.nupkg'
        urllib.request.urlretrieve(url,SDK)
    if digest(SDK)!=SDK_HASH:
        raise SystemExit('WebView2 SDK SHA-256 mismatch')
    dlls=['lib/net462/Microsoft.Web.WebView2.Core.dll',
          'lib/net462/Microsoft.Web.WebView2.WinForms.dll',
          'runtimes/win-x64/native/WebView2Loader.dll']
    with zipfile.ZipFile(SDK) as z:
        for key in dlls:
            (BUILD/Path(key).name).write_bytes(z.read(key))
    web = [ROOT/'index.html', ROOT/'vendor/three.module.min.js', ROOT/'vendor/OrbitControls.js',
           ROOT/'vendor/THREE-LICENSE.txt',ROOT/'notices/WebView2-LICENSE.txt',ROOT/'notices/WebView2-NOTICE.txt']
    web += sorted(p for p in (ROOT/'web/src').rglob('*') if p.suffix in {'.js','.css'})
    with zipfile.ZipFile(BUILD/'viewer.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in web:z.write(p,p.relative_to(ROOT).as_posix())
    (ROOT/'dist').mkdir(exist_ok=True)
    exe=ROOT/'dist/H1-Replay-v4.0.0-Windows-x64.exe'
    compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    cmd=[str(compiler),'/nologo','/codepage:65001','/platform:x64','/target:winexe','/optimize+',
         '/win32icon:windows/H1.ico','/win32manifest:windows/app.manifest','/out:'+str(exe.relative_to(ROOT))]
    cmd += ['/reference:'+lib+'.dll' for lib in ['System','System.Core','System.Drawing','System.Windows.Forms','System.IO.Compression']]
    cmd += ['/reference:build/'+Path(lib).name for lib in dlls[:2]]
    cmd += ['/resource:build/'+name+','+name for name in ['data.zip','viewer.zip']+[Path(lib).name for lib in dlls]]
    cmd = [arg.replace('/', '\\') if not arg.startswith('/') else '/'+arg[1:].replace('/', '\\')
           for arg in cmd+['windows/H1.cs']]
    subprocess.run(cmd,cwd=ROOT,check=True)
    print(exe.name,exe.stat().st_size,digest(exe))

if __name__=='__main__':
    build()
