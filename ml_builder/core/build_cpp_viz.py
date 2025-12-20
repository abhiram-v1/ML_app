"""
Automatic compilation utility for C++ visualization library.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional


def get_cpp_viz_source_files() -> list[Path]:
    """Get all C++ source files that need to be compiled."""
    cpp_viz_dir = Path(__file__).parent.parent.parent / "cpp_viz"
    source_files = []
    
    # Source files
    source_files.extend((cpp_viz_dir / "src").glob("**/*.cpp"))
    source_files.extend((cpp_viz_dir / "src").glob("**/*.h"))
    source_files.append(cpp_viz_dir / "CMakeLists.txt")
    
    return source_files


def get_cpp_viz_output() -> Optional[Path]:
    """Get the path to the compiled cpp_viz.pyd file."""
    return Path(__file__).parent / "cpp_viz.pyd"


def needs_rebuild() -> bool:
    """Check if the C++ library needs to be rebuilt."""
    output_file = get_cpp_viz_output()
    
    # If output doesn't exist, we need to build
    if not output_file.exists():
        return True
    
    # Check if any source file is newer than the output
    output_mtime = output_file.stat().st_mtime
    source_files = get_cpp_viz_source_files()
    
    for source_file in source_files:
        if source_file.exists() and source_file.stat().st_mtime > output_mtime:
            return True
    
    return False


def build_cpp_viz(verbose: bool = False) -> bool:
    """
    Build the C++ visualization library.
    
    Args:
        verbose: If True, show build output
        
    Returns:
        True if build succeeded, False otherwise
    """
    cpp_viz_dir = Path(__file__).parent.parent.parent / "cpp_viz"
    build_script = cpp_viz_dir / "build.bat"
    
    if not build_script.exists():
        print(f"Error: Build script not found at {build_script}")
        return False
    
    try:
        if verbose:
            print(f"Building C++ visualization library from {cpp_viz_dir}...")
            # On Windows, run the batch file directly
            if sys.platform == "win32":
                result = subprocess.run(
                    ["cmd", "/c", str(build_script)],
                    cwd=str(cpp_viz_dir),
                    check=True,
                    capture_output=False
                )
            else:
                result = subprocess.run(
                    [str(build_script)],
                    cwd=str(cpp_viz_dir),
                    check=True,
                    capture_output=False
                )
        else:
            # Run silently but capture errors
            if sys.platform == "win32":
                result = subprocess.run(
                    ["cmd", "/c", str(build_script)],
                    cwd=str(cpp_viz_dir),
                    check=True,
                    capture_output=True,
                    text=True
                )
            else:
                result = subprocess.run(
                    [str(build_script)],
                    cwd=str(cpp_viz_dir),
                    check=True,
                    capture_output=True,
                    text=True
                )
        
        # Verify output was created
        output_file = get_cpp_viz_output()
        if output_file.exists():
            if verbose:
                print(f"Build successful! Output: {output_file}")
            return True
        else:
            print(f"Warning: Build completed but output file not found at {output_file}")
            if verbose and hasattr(result, 'stdout') and result.stdout:
                print(f"Build output: {result.stdout}")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"Error building C++ visualization library: {e}")
        if hasattr(e, 'stderr') and e.stderr:
            error_msg = e.stderr.decode() if isinstance(e.stderr, bytes) else e.stderr
            print(f"Build error output: {error_msg}")
        if hasattr(e, 'stdout') and e.stdout:
            output_msg = e.stdout.decode() if isinstance(e.stdout, bytes) else e.stdout
            if verbose:
                print(f"Build output: {output_msg}")
        return False
    except FileNotFoundError:
        print("Error: Build tools (CMake, MSBuild) not found. Please install Visual Studio with C++ tools.")
        return False
    except Exception as e:
        print(f"Unexpected error during build: {e}")
        import traceback
        if verbose:
            traceback.print_exc()
        return False


def ensure_cpp_viz_built(force: bool = False, verbose: bool = False) -> bool:
    """
    Ensure the C++ visualization library is built.
    
    Args:
        force: If True, rebuild even if not needed
        verbose: If True, show build output
        
    Returns:
        True if library is available (built or already exists), False otherwise
    """
    output_file = get_cpp_viz_output()
    
    # If output exists and we're not forcing, check if rebuild is needed
    if not force and output_file.exists():
        if not needs_rebuild():
            if verbose:
                print("C++ visualization library is up to date.")
            return True
    
    # Need to build
    if verbose:
        print("C++ visualization library needs to be built...")
    
    return build_cpp_viz(verbose=verbose)


if __name__ == "__main__":
    # Allow running this script directly for testing
    import argparse
    parser = argparse.ArgumentParser(description="Build C++ visualization library")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if not needed")
    parser.add_argument("--verbose", action="store_true", help="Show build output")
    args = parser.parse_args()
    
    success = ensure_cpp_viz_built(force=args.force, verbose=args.verbose)
    sys.exit(0 if success else 1)

