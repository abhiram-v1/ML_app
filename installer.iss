; Inno Setup script for ML Builder (Beta)
; This creates a Windows installer that bundles the PyInstaller executable

#define AppName "Aurora ML Builder"
#define AppVersion "1.0.0-beta"
#define AppPublisher "Aurora ML"
#define AppURL "https://github.com/yourusername/aurora-ml-builder"
#define AppExeName "AuroraMLBuilder.exe"
#define OutputBaseFilename "AuroraMLBuilder_Setup"

[Setup]
; App info
AppId={{A1B2C3D4-E5F6-4A5B-8C9D-0E1F2A3B4C5D}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
LicenseFile=
OutputDir=Output
OutputBaseFilename={#OutputBaseFilename}
; Icon for installer - Inno Setup prefers .ico format
; If icon.ico doesn't exist, create it from icon.png using an online converter
; or image editing software. For now, using icon.png (Inno Setup 6 supports PNG)
SetupIconFile=icon.png
Compression=lzma
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
ArchitecturesInstallIn64BitMode=x64

; Installer appearance
; Note: For custom installer graphics, uncomment and specify paths:
; WizardImageFile=compiler:WizModernImage-IS.bmp
; WizardSmallImageFile=compiler:WizModernSmallImage-IS.bmp
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "quicklaunchicon"; Description: "{cm:CreateQuickLaunchIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked; OnlyBelowVersion: 6.1; Check: not IsAdminInstallMode

[Files]
; Main executable from PyInstaller
Source: "dist\AuroraMLBuilder.exe"; DestDir: "{app}"; Flags: ignoreversion
; Include any additional DLLs or data files if PyInstaller created a folder structure
Source: "dist\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\{#AppExeName}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon; IconFilename: "{app}\{#AppExeName}"
Name: "{userappdata}\Microsoft\Internet Explorer\Quick Launch\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: quicklaunchicon; IconFilename: "{app}\{#AppExeName}"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function InitializeSetup(): Boolean;
begin
  Result := True;
  // Check if .NET Framework or other prerequisites are needed
  // Add checks here if required
end;

function InitializeUninstall(): Boolean;
begin
  Result := True;
end;

