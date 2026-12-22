@echo off
chcp 936 >nul
setlocal
rem ============================================================
rem  Windows 双击启动脚本：启动服务并自动打开演示页面
rem  重要：本文件必须保存为 GBK/ANSI 编码 + CRLF 换行。
rem        若存成 UTF-8，中文 Windows 的 cmd 会按 GBK 解码而报错
rem        （报错形如 'xx' 不是内部或外部命令）。
rem ============================================================
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
  echo [错误] 没找到 .venv 虚拟环境，依赖还没装好。
  echo        请先按 README 的第 2 步创建环境并安装依赖，再双击本脚本。
  pause
  exit /b 1
)

echo 正在启动服务，就绪后会自动打开演示页面：http://127.0.0.1:8000/
echo 请保持本窗口开启；要停止服务请按 Ctrl+C 或直接关闭窗口。
echo.
".venv\Scripts\python.exe" run_demo.py serve --host 127.0.0.1 --port 8000 --open-browser
echo.
echo 服务已停止。若上面提示端口被占用，说明演示服务已经在运行，直接打开浏览器访问即可。
pause
endlocal
