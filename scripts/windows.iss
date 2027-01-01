#define AppVersion "1.0.0"
[Setup]
AppId={{B6B1EA55-A80E-4728-A3C0-C923C169F668}
AppName=Road review
AppVersion={#AppVersion}
AppVerName=Road review {#AppVersion}
AppPublisher=Road review
AppPublisherURL=https://github.com/ornab74/decisions_for_decisions
AppSupportURL=https://github.com/ornab74/decisions_for_decisions
DefaultDirName={localappdata}\Programs\Road review
DefaultGroupName=Road review
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename=RoadReview-{#AppVersion}-Windows-x64-setup
SetupIconFile=..\docs\road-review.ico
UninstallDisplayIcon={app}\RoadReview.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableProgramGroupPage=yes
DisableWelcomePage=no
ShowLanguageDialog=no
CloseApplications=yes
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts"; Flags: unchecked
[Files]
Source: "..\dist\RoadReview\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\Road review"; Filename: "{app}\RoadReview.exe"; Parameters: "gui"; WorkingDir: "{app}"
Name: "{group}\Road review terminal"; Filename: "{cmd}"; Parameters: "/d /c """"{app}\RoadReview.exe"" tui"""; WorkingDir: "{app}"; IconFilename: "{app}\RoadReview.exe"
Name: "{group}\Quick start"; Filename: "{app}\START-HERE.txt"
Name: "{userdesktop}\Road review"; Filename: "{app}\RoadReview.exe"; Parameters: "gui"; WorkingDir: "{app}"; Tasks: desktopicon
[Run]
Filename: "{app}\RoadReview.exe"; Parameters: "gui"; Description: "Start Road review"; Flags: nowait postinstall skipifsilent
