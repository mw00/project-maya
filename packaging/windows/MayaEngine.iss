; SPDX-License-Identifier: MIT
; MayaEngine v2.0.0 Per-User Zero-Terminal Windows Installer (Inno Setup 6)
; Unified unique private staging, activation, ledger, checked uninstall, rollback, and 6-language UI (P0-D1 / R3-02 / 3A).

#define MyAppName "MayaEngine"
#define MyAppVersion "2.0.1"
#define MyAppPublisher "MayaEngine Contributors"
#define MyAppURL "https://github.com/mw00/MayaEngine"
#define MyAppLauncher "launcher.pyw"

[Setup]
AppId={{8D6B4F9E-4C2B-4A1E-9F02-2000MAYAENG01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={localappdata}\MayaEngine
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
AllowNoIcons=yes
OutputDir=dist
OutputBaseFilename=MayaEngine-Setup-{#MyAppVersion}-win-x64
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ChangesEnvironment=yes
UninstallDisplayName={#MyAppName} {#MyAppVersion}
VersionInfoVersion=2.0.1.0
VersionInfoProductName={#MyAppName}
VersionInfoDescription=MayaEngine Zero-Terminal Installer

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[CustomMessages]
english.MayaShortcut=Create a &Desktop shortcut
english.MayaExtra=Additional shortcuts:
english.MayaPath=Add MayaEngine CLI (maya) to per-user PATH
english.MayaCli=Command-line access:
english.MayaLaunch=Launch MayaEngine
english.MayaRemove=Uninstall MayaEngine

brazilianportuguese.MayaShortcut=Criar atalho na área de &trabalho
brazilianportuguese.MayaExtra=Atalhos adicionais:
brazilianportuguese.MayaPath=Adicionar a CLI do MayaEngine (maya) ao PATH do usuário
brazilianportuguese.MayaCli=Acesso por linha de comando:
brazilianportuguese.MayaLaunch=Iniciar o MayaEngine
brazilianportuguese.MayaRemove=Desinstalar o MayaEngine

chinesesimplified.MayaShortcut=创建桌面快捷方式(&D)
chinesesimplified.MayaExtra=其他快捷方式：
chinesesimplified.MayaPath=将 MayaEngine CLI (maya) 添加到用户 PATH
chinesesimplified.MayaCli=命令行访问：
chinesesimplified.MayaLaunch=启动 MayaEngine
chinesesimplified.MayaRemove=卸载 MayaEngine

japanese.MayaShortcut=デスクトップにショートカットを作成(&D)
japanese.MayaExtra=追加のショートカット：
japanese.MayaPath=MayaEngine CLI (maya) をユーザーの PATH に追加
japanese.MayaCli=コマンドラインからの利用：
japanese.MayaLaunch=MayaEngine を起動
japanese.MayaRemove=MayaEngine をアンインストール

spanish.MayaShortcut=Crear un acceso directo en el &escritorio
spanish.MayaExtra=Accesos directos adicionales:
spanish.MayaPath=Añadir la CLI de MayaEngine (maya) al PATH del usuario
spanish.MayaCli=Acceso por línea de comandos:
spanish.MayaLaunch=Iniciar MayaEngine
spanish.MayaRemove=Desinstalar MayaEngine

german.MayaShortcut=&Desktopverknüpfung erstellen
german.MayaExtra=Weitere Verknüpfungen:
german.MayaPath=MayaEngine CLI (maya) zum Benutzer-PATH hinzufügen
german.MayaCli=Befehlszeilenzugriff:
german.MayaLaunch=MayaEngine starten
german.MayaRemove=MayaEngine deinstallieren

[Tasks]
Name: "desktopicon"; Description: "{cm:MayaShortcut}"; GroupDescription: "{cm:MayaExtra}"; Flags: unchecked
Name: "addtopath"; Description: "{cm:MayaPath}"; GroupDescription: "{cm:MayaCli}"

[Files]
; Stage the complete installer payload ONLY in Inno Setup's unique per-run private {tmp} directory
; so {app} is NEVER touched before install-per-user.ps1 completes verification & ownership-checked promotion (R3-02).
Source: "stage\app\*"; DestDir: "{tmp}\maya-stage\app"; Flags: ignoreversion recursesubdirs createallsubdirs deleteafterinstall
Source: "stage\bin\*"; DestDir: "{tmp}\maya-stage\bin"; Flags: ignoreversion recursesubdirs createallsubdirs deleteafterinstall
Source: "stage\runtime\*"; DestDir: "{tmp}\maya-stage\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs deleteafterinstall
#ifdef ALLOW_DEV_UNSIGNED
Source: "stage\release-bundle.zip"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion skipifsourcedoesntexist deleteafterinstall nocompression
#else
Source: "stage\release-bundle.zip"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall nocompression
#endif
Source: "stage\launcher.pyw"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\uninstall.ps1"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\install-per-user.ps1"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\LICENSE"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\LICENSES.md"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\NOTICE"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\TRADEMARKS.md"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall
Source: "stage\LICENSE.maya-core"; DestDir: "{tmp}\maya-stage"; Flags: ignoreversion deleteafterinstall

[Icons]
Name: "{autoprograms}\{cm:MayaRemove}"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\runtime\python\pythonw.exe"; Parameters: "-I -X utf8 ""{app}\launcher.pyw"" --data-dir ""{app}""{code:MayaPostInstallLangArg}"; Description: "{cm:MayaLaunch}"; Flags: nowait postinstall skipifsilent runhidden; Check: FileExists(ExpandConstant('{app}\install_manifest.json')) and FileExists(ExpandConstant('{app}\runtime\python\pythonw.exe'))

[Code]
function QuotePS(const S: string): string;
begin
  Result := '"' + S + '"';
end;

function MayaCanonicalLang(Param: string): string;
var
  LangName: string;
begin
  LangName := ActiveLanguage;
  if LangName = 'brazilianportuguese' then
    Result := 'pt-BR'
  else if LangName = 'chinesesimplified' then
    Result := 'zh-CN'
  else if LangName = 'japanese' then
    Result := 'ja'
  else if LangName = 'spanish' then
    Result := 'es'
  else if LangName = 'german' then
    Result := 'de'
  else
    Result := 'en';
end;

function MayaPostInstallLangArg(Param: string): string;
begin
  if FileExists(ExpandConstant('{app}\config\ui_prefs.json')) then
    Result := ''
  else
    Result := ' --lang ' + MayaCanonicalLang('');
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  StageDir: string;
  ScriptPath: string;
  Params: string;
  ErrorLogPath, SavedLogPath, Summary, Failure: string;
  LogBytes: AnsiString;
  ResultCode: Integer;
  Ok: Boolean;
begin
  if CurStep = ssPostInstall then
  begin
    StageDir := ExpandConstant('{tmp}\maya-stage');
    ScriptPath := StageDir + '\install-per-user.ps1';
    ErrorLogPath := ExpandConstant('{tmp}\maya-install-error.log');
    Params := '-NoProfile -ExecutionPolicy Bypass -File ' + QuotePS(ScriptPath)
      + ' -PayloadDir ' + QuotePS(StageDir)
      + ' -InstallDir ' + QuotePS(ExpandConstant('{app}'))
      + ' -DataDir ' + QuotePS(ExpandConstant('{app}'))
      + ' -ErrorLogPath ' + QuotePS(ErrorLogPath)
      + ' -RequireGuiDeps';
    if WizardIsTaskSelected('desktopicon') then
      Params := Params + ' -CreateDesktopShortcut';
    if not WizardIsTaskSelected('addtopath') then
      Params := Params + ' -SkipPathUpdate';

    Ok := Exec('powershell.exe', Params, ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
    if (not Ok) or (ResultCode <> 0) then
    begin
      if not Ok then
        Failure := 'Could not start PowerShell: ' + SysErrorMessage(ResultCode)
      else
        Failure := 'MayaEngine installation failed (exit code ' + IntToStr(ResultCode) + ').';
      if FileExists(ErrorLogPath) then
      begin
        if LoadStringFromFile(ErrorLogPath, LogBytes) then
        begin
          Summary := Utf8Decode(LogBytes);
          StringChangeEx(Summary, #13#10, ' ', True);
          StringChangeEx(Summary, #13, ' ', True);
          StringChangeEx(Summary, #10, ' ', True);
          Summary := Trim(Summary);
          if Length(Summary) > 400 then
            Summary := Copy(Summary, 1, 397) + '...';
          Failure := Failure + #13#10 + Summary;
        end;
        SavedLogPath := GetEnv('TEMP');
        if SavedLogPath = '' then
          SavedLogPath := ExpandConstant('{localappdata}\Temp');
        SavedLogPath := AddBackslash(SavedLogPath) + 'MayaEngine-install-error.log';
        if CopyFile(ErrorLogPath, SavedLogPath, False) then
          Failure := Failure + #13#10 + 'Log: ' + SavedLogPath
        else
          Failure := Failure + #13#10 + 'Log (until Setup exits): ' + ErrorLogPath;
      end;
      RaiseException(Failure);
    end;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  ScriptPath: string;
  Params: string;
  ResultCode: Integer;
  Ok: Boolean;
begin
  if CurUninstallStep = usUninstall then
  begin
    ScriptPath := ExpandConstant('{app}\uninstall.ps1');
    if not FileExists(ScriptPath) then
    begin
      RaiseException('MayaEngine verified uninstaller script is missing: ' + ScriptPath);
    end;
    Params := '-NoProfile -ExecutionPolicy Bypass -File ' + QuotePS(ScriptPath)
      + ' -InstallDir ' + QuotePS(ExpandConstant('{app}'));
    Ok := Exec('powershell.exe', Params, ExpandConstant('{tmp}'), SW_HIDE, ewWaitUntilTerminated, ResultCode);
    if (not Ok) or (ResultCode <> 0) then
    begin
      RaiseException('MayaEngine ledger-verified uninstall failed (exit code ' + IntToStr(ResultCode) + '); unowned files and user data were left untouched.');
    end;
  end;
end;
