; Baut das Windows-Installationsprogramm (Inno Setup 6): iscc /DVersion=3.0 /DQuelle=<Ordner> setup.iss
#define Name "DJ Karaoke Studio"
[Setup]
AppId={{7C0B2F5E-3B0A-4E0B-9B1D-5D1C6A3E9F42}
AppName={#Name}
AppVersion={#Version}
AppPublisher=waldmann100
AppPublisherURL=https://github.com/waldmann100/dj-karaoke-studio
DefaultDirName={%USERPROFILE}\{#Name}
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=DJ-Karaoke-Studio-{#Version}-Windows
SetupIconFile=symbol.ico
UninstallDisplayIcon={app}\Programm\symbol.ico
UninstallDisplayName={#Name}
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=yes
CloseApplications=no

[Languages]
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
de.Desktop=Symbol auf dem Desktop anlegen
en.Desktop=Create a desktop icon
de.Starten=DJ Karaoke Studio jetzt starten
en.Starten=Start DJ Karaoke Studio now
de.Loeschen=Sollen auch alle Songs und Texte endgültig gelöscht werden?%n%nBei „Nein“ bleiben sie erhalten in:%n%1
en.Loeschen=Do you also want to permanently delete all songs and lyrics?%n%nIf you choose "No", they stay in:%n%1

[Tasks]
Name: "desktop"; Description: "{cm:Desktop}"

[InstallDelete]
Type: filesandordirs; Name: "{app}\Programm\python"

[Files]
Source: "{#Quelle}\*"; DestDir: "{app}\Programm"; Flags: recursesubdirs createallsubdirs ignoreversion

[Dirs]
Name: "{app}\Songs"; Flags: uninsneveruninstall
Name: "{app}\Modelle"

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\Programm\python\pythonw.exe"; Parameters: """{app}\Programm\karaoke_studio.py"""; WorkingDir: "{app}\Programm"; IconFilename: "{app}\Programm\symbol.ico"; AppUserModelID: "local.dj-karaoke.studio"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\Programm\python\pythonw.exe"; Parameters: """{app}\Programm\karaoke_studio.py"""; WorkingDir: "{app}\Programm"; IconFilename: "{app}\Programm\symbol.ico"; AppUserModelID: "local.dj-karaoke.studio"; Tasks: desktop

[Run]
Filename: "{app}\Programm\python\pythonw.exe"; Parameters: """{app}\Programm\karaoke_studio.py"""; WorkingDir: "{app}\Programm"; Description: "{cm:Starten}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\Programm"
Type: filesandordirs; Name: "{app}\Modelle"

[Code]
procedure Beenden(Ordner: String);
var Code: Integer;
begin
  if FileExists(Ordner + '\Programm\python\python.exe') then
    Exec(Ordner + '\Programm\python\python.exe', '"' + Ordner + '\Programm\karaoke_studio.py" --beenden', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Beenden(ExpandConstant('{app}'));
  Result := '';
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
begin
  if Step = usUninstall then
    Beenden(ExpandConstant('{app}'));
  if Step = usPostUninstall then
  begin
    { ohne Rückfrage (stille Deinstallation) bleiben die Songs immer erhalten }
    if DirExists(ExpandConstant('{app}\Songs')) and not UninstallSilent then
      if MsgBox(FmtMessage(CustomMessage('Loeschen'), [ExpandConstant('{app}\Songs')]), mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(ExpandConstant('{app}\Songs'), True, True, True);
    RemoveDir(ExpandConstant('{app}\Songs'));
    RemoveDir(ExpandConstant('{app}'));
  end;
end;
