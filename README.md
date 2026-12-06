# Translate Anywhere

Windows 10/11 桌面取词、选中文本和截图翻译。

## 安装与启动

- **安装包 / 便携版（推荐）**：前往 [GitHub Releases](https://github.com/trialyszr/translate-anywhere/releases) 下载 `Translate-Anywhere-Setup-*.exe` 安装，或下载 `Translate-Anywhere-Portable-*.zip` 解压后直接运行 `Translate Anywhere.exe`（无需预先安装 Python）。
- **源码运行**：双击 [start.bat](start.bat) 启动。首次启动需要 Python 3.10 或更新版本，并会在项目目录创建虚拟环境、从 PyPI 安装依赖。

首次启动时，在「翻译 API」中填写 **API 地址、模型、目标语言**，点击「测试连接」，然后保存。关闭设置窗口后，程序会继续在 Windows 托盘运行，取词、选中文本翻译和快捷键仍可使用。

已配置后，下次启动直接进入托盘。左键点击「Translate Anywhere」图标可重新打开设置。右键菜单中的「取词」和「选中文本翻译」可以独立开启或关闭，勾选表示开启，切换后立即生效并保存。菜单里也可以退出程序。重复双击启动器会打开当前实例的设置。托盘图标的位置由 Windows 的任务栏设置决定。

| 操作 | 用法 |
| --- | --- |
| 取词 | 按住 Alt，把鼠标停在单词上约半秒。目标语言为中文时优先查本地离线词典（含音标和词性，支持常见词形还原）；未收录时若已配置翻译 API 则自动回退。也可以切换成直接悬停。 |
| 选中文本 | 拖选、双击或用键盘选中文字，中文自动译成英文，英文自动译成简体中文；选中英文单词或已收录短语时优先查本地离线词典（带音标和词性），整句或中文回退到翻译 API。默认选中后自动翻译，也可在「触发方式」中切换为「选中后按快捷键翻译」（默认 Ctrl + Alt，与悬停取词相同的录入方式，支持单个或多个修饰键，或单独使用鼠标侧键 Mouse4 / Mouse5）。译文弹窗按取消快捷键（默认 Esc）或取消选中文本后关闭。对辅助功能读不到的选区，程序会尝试复制当前选区并恢复原剪贴板内容。 |
| 截图 | 按 Ctrl + Alt + D，或右键托盘图标选择「截图翻译」。用左键拖出矩形，识别到的文字会在原处替换成译文。按 Esc 或右键可取消框选。 |
| 剪贴板 | 手动复制文字，再按 Ctrl + Shift + Y。也可以点击设置里的「翻译剪贴板」。 |
| OCR | 普通取词失败时，识别鼠标附近的画面。可在程序里选择已安装的 OCR 语言。 |

表中为默认按键。在设置的「快捷键」页，点击某一项的按键按钮，再直接按下想用的键，如 `Ctrl + Alt + D` 或 `F8`。悬停取词和选中文本翻译都支持单个或多个修饰键，也可以单独使用一个鼠标侧键（`Mouse4` 或 `Mouse5`）。录入时按住所选侧键，直到按钮显示对应名称。点击「保存设置」后，在「按住快捷键悬停」模式下，按住所设按键并将鼠标停在单词上约半秒即可取词。鼠标侧键也可能触发其他应用的原有操作，例如浏览器的前进或后退。若全局快捷键被其他程序或系统占用，原有设置会保留。「恢复默认快捷键」会将这五项恢复为默认值，保存后应用。

取词和选中文本翻译单词或短语时会标注词性，例如 `adj. 有趣的`。翻译完成后可在弹窗复制译文。选中文本的译文可按取消快捷键（默认 Esc）关闭，或随原应用取消选中而关闭；自动模式下重新选择文字会更新译文。对只能通过复制读取的应用，程序会在点击或使用常见编辑键后重新检查选区。取词和剪贴板结果可按 Esc、点击外部或移开鼠标收起。

截图翻译在本机识别文字块并保留坐标，复用 OCR 引擎对疑似漏读的文字区域做局部复识，并将同一段落的连续多行合并后送往翻译 API（只接收编号和文字）。等待期间会在选区位置显示加载提示，可按取消快捷键停止后续批次。大选区最多同时翻译两批，遇到 API 限流后改为逐批发送。全部完成后按编号画回对应区域：纯色背景直接填平无晕染，复杂背景局部修复并保留检测到的下划线和分隔线；译文超出原框或遇到强纹理背景时自动向右扩展或使用半透明圆角底板显示。在译图上按住左键可临时对照原图，右键菜单可复制译文、复制译图或保存译图。

取词、选中文本、剪贴板和截图翻译会在当前运行期间缓存成功的译文。原文、翻译方式和 API 配置相同时，可直接复用译文。截图仍会重新识别文字，并复用内容和顺序相同的批次。缓存最多保留 512 条，退出程序后清空。「测试连接」每次都会请求 API。

## API 格式

程序使用 OpenAI 兼容的 Chat Completions 接口。API 地址可填带版本路径的基础地址（如 `http://127.0.0.1:11434/v1`），也可以填以 `/chat/completions` 结尾的完整地址。模型填写服务端实际提供的名称。服务需要鉴权时，可在设置中填写密钥，或使用 `TRANSLATE_ANYWHERE_API_KEY` 环境变量。

使用 DeepSeek 官方 API（`api.deepseek.com`）时，程序会在每次请求中关闭思考模式。

请求使用 `POST`，原文位于 `messages` 的用户消息中，程序从 `choices[0].message.content` 读取译文。每次请求最多 5,000 字符。OCR 在本机完成，发送给配置的 API 的是提取出的文字和翻译指令。

设置保存在 `%LOCALAPPDATA%\Translater\settings.json`，填写的密钥用当前 Windows 用户的 DPAPI 加密。如果 OCR 下拉框里缺少所需语言，请在 Windows 的「时间和语言」设置里安装相应的语言和 OCR 功能。

## 离线词典（取词与选中英文单词）

在设置的「触发方式」页可以开启「取词和选中英文单词优先使用本地离线词典」：

- 点击 **「下载 ECDICT」** 可直接下载开源 [ECDICT](https://github.com/skywind3000/ECDICT) SQLite 词典并安装到项目目录下的 `Localdict/stardict.db`（`Localdict/` 已在 `.gitignore` 中忽略，不进入仓库）。
- 也可以点击 **「导入…」** 选择本地已有的 ECDICT `.db` / `.sqlite`、`.csv` 或 `.zip` 文件（`.csv` 会自动转为带索引的 SQLite），或在输入框中留空以使用默认路径。
- 仅安装离线词典、不配置 API 时也可以正常使用英文悬停取词与单词选译；遇到词典未收录的词、整句或非英文内容时，若已配置翻译 API 会自动回退到 API。

## 开发与测试

单元测试覆盖快捷键解析、离线词典查询与导入、设置读写、翻译请求与缓存、截图分批和译图合成，可以在 Linux / WSL 下运行。依赖 Windows UI Automation 和 OCR 的部分只在 Windows 上测试。

```bash
python3 -m venv .venv-wsl          # 系统没有 ensurepip 时，加 --without-pip 并用 get-pip.py 安装 pip
.venv-wsl/bin/python -m pip install -r requirements-dev.txt
.venv-wsl/bin/python -m pytest
```

Windows 上可以直接复用启动器创建的环境：`.venv\Scripts\python -m pip install -r requirements-dev.txt`，然后运行 `.venv\Scripts\python -m pytest`。

### 本地打包与自动发布

在 Windows 上安装 `pyinstaller` 与 [Inno Setup 6](https://jrsoftware.org/isinfo.php) 后，可直接运行：

```powershell
python packaging/build.py --version 1.0.0
```

产物会输出到 `dist/release/`（包含安装包 `Setup.exe`、绿色版 `Portable.zip` 和 `SHA256SUMS.txt`）。推送 `v*` 标签（如 `v1.0.0`）时，[release.yml](.github/workflows/release.yml) 也会在 GitHub Actions 的 Windows 环境中自动跑测试、构建并发布到 GitHub Releases。

## 开源许可与致谢

本项目基于 [MIT License](LICENSE) 开源。

项目使用并感谢以下开源组件与数据：
- [ECDICT](https://github.com/skywind3000/ECDICT)（MIT）— 离线英汉词典数据
- [uiautomation](https://github.com/yinkaisheng/Python-UIAutomation-for-Windows)（Apache-2.0）、[pywinrt](https://github.com/pywinrt/pywinrt)（MIT）— Windows 辅助功能与本地 OCR
- [pystray](https://github.com/moses-palmer/pystray)（LGPL-3.0）— Windows 系统托盘支持
- [Pillow](https://python-pillow.org/)（MIT-CMU）、[OpenCV](https://opencv.org/)（Apache-2.0）、[NumPy](https://numpy.org/)（BSD-3-Clause）— 截图与译图合成
