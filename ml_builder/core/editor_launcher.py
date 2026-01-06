"""
External Code Editor Launcher

Detects and launches external code editors (VS Code, Cursor, etc.)
for editing Python code in custom nodes.
"""

import os
import subprocess
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Optional, Tuple
from dataclasses import dataclass


@dataclass
class EditorInfo:
    """Information about an available code editor."""
    name: str
    command: str
    is_available: bool


def detect_editors() -> list[EditorInfo]:
    """
    Detect available code editors on the system.
    
    Returns:
        List of EditorInfo objects for available editors
    """
    editors = []
    
    # Check for Cursor (prioritize as user is likely using it)
    cursor_cmd = shutil.which("cursor")
    if cursor_cmd:
        editors.append(EditorInfo("Cursor", cursor_cmd, True))
    else:
        # Try common paths on Windows
        cursor_paths = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "cursor" / "Cursor.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Cursor" / "Cursor.exe",
        ]
        for p in cursor_paths:
            if p.exists():
                editors.append(EditorInfo("Cursor", str(p), True))
                break
    
    # Check for VS Code
    code_cmd = shutil.which("code")
    if code_cmd:
        editors.append(EditorInfo("VS Code", code_cmd, True))
    else:
        # Try common paths on Windows
        code_paths = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Microsoft VS Code" / "Code.exe",
            Path(os.environ.get("PROGRAMFILES", "")) / "Microsoft VS Code" / "Code.exe",
        ]
        for p in code_paths:
            if p.exists():
                editors.append(EditorInfo("VS Code", str(p), True))
                break
    
    # Check for VS Code Insiders
    code_insiders_cmd = shutil.which("code-insiders")
    if code_insiders_cmd:
        editors.append(EditorInfo("VS Code Insiders", code_insiders_cmd, True))
    
    # Check for Sublime Text
    subl_cmd = shutil.which("subl")
    if subl_cmd:
        editors.append(EditorInfo("Sublime Text", subl_cmd, True))
    
    # Check for Notepad++ (Windows)
    npp_paths = [
        Path(os.environ.get("PROGRAMFILES", "")) / "Notepad++" / "notepad++.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Notepad++" / "notepad++.exe",
    ]
    for p in npp_paths:
        if p.exists():
            editors.append(EditorInfo("Notepad++", str(p), True))
            break
    
    return editors


def get_preferred_editor() -> Optional[EditorInfo]:
    """
    Get the preferred (first available) code editor.
    
    Priority order: Cursor > VS Code > VS Code Insiders > Sublime > Notepad++
    
    Returns:
        EditorInfo for the preferred editor, or None if none found
    """
    editors = detect_editors()
    return editors[0] if editors else None


class ExternalCodeEditor:
    """
    Manages editing code in an external editor.
    
    Creates a temporary file, opens it in an editor, and watches for changes.
    """
    
    def __init__(
        self,
        node_id: str,
        initial_code: str = "",
        on_code_changed: Optional[Callable[[str], None]] = None,
    ):
        self.node_id = node_id
        self.initial_code = initial_code
        self.on_code_changed = on_code_changed
        
        self._temp_file: Optional[Path] = None
        self._watcher_thread: Optional[threading.Thread] = None
        self._stop_watching = False
        self._last_mtime: float = 0
        self._editor_process: Optional[subprocess.Popen] = None
    
    def _create_temp_file(self) -> Path:
        """Create a temporary Python file with the initial code."""
        # Create temp file with meaningful name
        temp_dir = Path(tempfile.gettempdir()) / "aurora_ml_builder"
        temp_dir.mkdir(exist_ok=True)
        
        # Use node_id in filename for identification
        safe_node_id = self.node_id.replace("-", "_")[:20]
        temp_file = temp_dir / f"node_{safe_node_id}.py"
        
        # Add header comment
        header = f'''# Aurora ML Builder - Custom Python Code
# Node ID: {self.node_id}
# 
# Available variables:
#   df - The input DataFrame from previous node
#   inputs - Dictionary of all connected inputs
#   result - Set this variable to return a value
#
# Save this file to update the node. Close to finish editing.
# ============================================================

'''
        
        content = header + self.initial_code
        temp_file.write_text(content, encoding="utf-8")
        self._last_mtime = temp_file.stat().st_mtime
        
        return temp_file
    
    def _watch_file(self) -> None:
        """Watch the temp file for changes and notify when modified."""
        while not self._stop_watching and self._temp_file:
            try:
                if self._temp_file.exists():
                    current_mtime = self._temp_file.stat().st_mtime
                    if current_mtime > self._last_mtime:
                        self._last_mtime = current_mtime
                        
                        # Read the updated code
                        content = self._temp_file.read_text(encoding="utf-8")
                        
                        # Remove header comments (everything before the separator line)
                        lines = content.split("\n")
                        code_lines = []
                        found_separator = False
                        for line in lines:
                            if "============" in line:
                                found_separator = True
                                continue
                            if found_separator:
                                code_lines.append(line)
                        
                        if found_separator:
                            code = "\n".join(code_lines).strip()
                        else:
                            # No separator found, use entire content
                            code = content.strip()
                        
                        # Notify callback
                        if self.on_code_changed:
                            self.on_code_changed(code)
                
                time.sleep(0.5)  # Check every 500ms
                
            except Exception:
                # File might be being written, ignore and retry
                time.sleep(0.5)
    
    def open(self, editor_info: Optional[EditorInfo] = None) -> Tuple[bool, str]:
        """
        Open the code in an external editor.
        
        Args:
            editor_info: Specific editor to use, or None to auto-detect
            
        Returns:
            Tuple of (success, message)
        """
        if editor_info:
            editor = editor_info
        else:
            editor = get_preferred_editor()
            
        if not editor:
            print("[DEBUG] No editor found")
            return False, "No code editor found. Please install VS Code or Cursor."
        
        print(f"[DEBUG] Opening editor: {editor.name} at {editor.command}")
        
        # Create temp file
        self._temp_file = self._create_temp_file()
        print(f"[DEBUG] Created temp file: {self._temp_file}")
        
        try:
            # Launch editor
            # Use subprocess.Popen to not block
            # On Windows, some editors need shell=True
            cmd = [editor.command, str(self._temp_file)]
            print(f"[DEBUG] Executing command: {cmd}")
            
            # Check if command is an .exe file (Windows)
            use_shell = False
            if os.name == 'nt' and editor.command.endswith('.exe'):
                # For .exe files, we can call directly
                use_shell = False
            elif os.name == 'nt':
                # For commands like "code" or "cursor", might need shell
                use_shell = True
            
            self._editor_process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=use_shell,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' and not use_shell else 0,
            )
            
            print(f"[DEBUG] Editor process started: PID {self._editor_process.pid}")
            
            # Start file watcher thread
            self._stop_watching = False
            self._watcher_thread = threading.Thread(target=self._watch_file, daemon=True)
            self._watcher_thread.start()
            
            print(f"[DEBUG] File watcher thread started")
            
            return True, f"Opened in {editor.name}"
            
        except Exception as e:
            import traceback
            error_msg = f"Failed to open editor: {str(e)}\n{traceback.format_exc()}"
            print(f"[DEBUG] Error: {error_msg}")
            return False, error_msg
    
    def close(self) -> Optional[str]:
        """
        Stop watching and clean up.
        
        Returns:
            The final code content, or None if file doesn't exist
        """
        self._stop_watching = True
        
        # Wait for watcher to stop
        if self._watcher_thread and self._watcher_thread.is_alive():
            self._watcher_thread.join(timeout=1.0)
        
        # Read final code
        final_code = None
        if self._temp_file and self._temp_file.exists():
            try:
                content = self._temp_file.read_text(encoding="utf-8")
                # Parse out the code (remove header)
                lines = content.split("\n")
                code_lines = []
                found_separator = False
                for line in lines:
                    if "============" in line:
                        found_separator = True
                        continue
                    if found_separator:
                        code_lines.append(line)
                
                if found_separator:
                    final_code = "\n".join(code_lines).strip()
                else:
                    final_code = content.strip()
                    
            except Exception:
                pass
        
        # Clean up temp file
        if self._temp_file and self._temp_file.exists():
            try:
                self._temp_file.unlink()
            except Exception:
                pass
        
        self._temp_file = None
        return final_code
    
    @property
    def temp_file_path(self) -> Optional[Path]:
        """Get the path to the temp file."""
        return self._temp_file


# Global registry of active editors (node_id -> ExternalCodeEditor)
_active_editors: dict[str, ExternalCodeEditor] = {}


def open_external_editor(
    node_id: str,
    initial_code: str,
    on_code_changed: Optional[Callable[[str], None]] = None,
    editor_name: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Open code in an external editor.
    
    If an editor is already open for this node, brings it to focus.
    
    Args:
        node_id: The node ID
        initial_code: Initial code content
        on_code_changed: Callback when code is modified
        editor_name: Optional name of editor to use (e.g. "VS Code", "Cursor")
        
    Returns:
        Tuple of (success, message)
    """
    # Find specific editor if requested
    target_editor = None
    if editor_name:
        editors = detect_editors()
        for ed in editors:
            if ed.name == editor_name:
                target_editor = ed
                break
    
    # Check if already open
    if node_id in _active_editors:
        editor = _active_editors[node_id]
        if editor.temp_file_path and editor.temp_file_path.exists():
            # Try to re-open/focus
            # Use requested editor or fallback to preferred
            reopen_editor = target_editor if target_editor else get_preferred_editor()
            
            if reopen_editor:
                subprocess.Popen(
                    [reopen_editor.command, str(editor.temp_file_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True, "Editor already open, bringing to focus"
    
    # Create new editor
    editor = ExternalCodeEditor(node_id, initial_code, on_code_changed)
    success, message = editor.open(target_editor)
    
    if success:
        _active_editors[node_id] = editor
    
    return success, message


def close_external_editor(node_id: str) -> Optional[str]:
    """
    Close the external editor for a node.
    
    Args:
        node_id: The node ID
        
    Returns:
        The final code content, or None
    """
    if node_id in _active_editors:
        editor = _active_editors.pop(node_id)
        return editor.close()
    return None


def is_editor_open(node_id: str) -> bool:
    """Check if an external editor is open for a node."""
    return node_id in _active_editors

