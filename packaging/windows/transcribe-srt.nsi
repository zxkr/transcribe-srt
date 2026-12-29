; Windows installer for transcribe-srt (per-user, no admin required).
Unicode true
!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "0.1.0"
!endif
!ifndef SOURCE_DIR
  !define SOURCE_DIR "..\..\target\release"
!endif
!ifndef REPO_ROOT
  !define REPO_ROOT "..\.."
!endif
!ifndef OUT_FILE
  !define OUT_FILE "transcribe-srt-${VERSION}-setup.exe"
!endif

Name "transcribe-srt"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\transcribe-srt"
InstallDirRegKey HKCU "Software\transcribe-srt" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma
BrandingText "transcribe-srt"

!define MUI_ICON "${REPO_ROOT}\assets\icon.ico"
!define MUI_UNICON "${REPO_ROOT}\assets\icon.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\transcribe-desktop.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Start transcribe-srt"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  SetShellVarContext current
FunctionEnd

Section "transcribe-srt" SecMain
  SectionIn RO
  SetOutPath "$INSTDIR"
  File "${SOURCE_DIR}\transcribe-desktop.exe"
  File "${SOURCE_DIR}\transcribe-srt.exe"
  File "${SOURCE_DIR}\transcribe-srt-quantizer.exe"
  ; ONNX Runtime and provider DLLs copied next to the executables by the build.
  File "${SOURCE_DIR}\*.dll"
  File "${REPO_ROOT}\README.md"
  File "${REPO_ROOT}\CHANGELOG.md"
  File "${REPO_ROOT}\LICENSE"
  File "${REPO_ROOT}\THIRD_PARTY_NOTICES.md"
  File "${REPO_ROOT}\crates\asr-core\resources\SILERO_LICENSE_MIT"
  WriteUninstaller "$INSTDIR\uninstall.exe"

  CreateDirectory "$SMPROGRAMS\transcribe-srt"
  CreateShortcut "$SMPROGRAMS\transcribe-srt\transcribe-srt.lnk" "$INSTDIR\transcribe-desktop.exe" "" "$INSTDIR\transcribe-desktop.exe" 0
  CreateShortcut "$SMPROGRAMS\transcribe-srt\Uninstall transcribe-srt.lnk" "$INSTDIR\uninstall.exe"

  WriteRegStr HKCU "Software\transcribe-srt" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "DisplayName" "transcribe-srt"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "Publisher" "transcribe-srt"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "DisplayIcon" "$INSTDIR\transcribe-desktop.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\transcribe-srt\transcribe-srt.lnk"
  Delete "$SMPROGRAMS\transcribe-srt\Uninstall transcribe-srt.lnk"
  RMDir "$SMPROGRAMS\transcribe-srt"
  ; Config (%APPDATA%) and downloaded models (%LOCALAPPDATA%) are user data
  ; and deliberately survive an uninstall.
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\transcribe-srt"
  DeleteRegKey HKCU "Software\transcribe-srt"
SectionEnd
