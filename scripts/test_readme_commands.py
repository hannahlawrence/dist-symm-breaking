#!/usr/bin/env python3
"""
Test script that automatically extracts and runs all python main.py commands from README.md.

Each command is run for 1 epoch with wandb disabled, and outputs are saved to $DATA_DIR/test_outputs/.
Failed runs are reported with the command and error message.

Usage:
    python scripts/test_readme_commands.py

Options:
    --dry-run           Print commands without running them
    --readme PATH       Path to README.md (default: ../README.md)
    --epochs N          Number of epochs to run (default: 1)
    --max-batches N     Stop after N batches per epoch (default: 5, for quick testing)
    --filter REGEX      Only run commands matching this regex
    --datasets D [D...] Only run tests for specified dataset(s)
                        Available: swiss_roll, mnist, qm9, local_qm9, qm7, modelnet, md17, oc20
    --timeout SECS      Timeout per command in seconds (default: 600)
    --stop-on-failure   Stop immediately when a test fails
    --cleanup           Remove all outputs after tests complete
    --keep-failed       Keep outputs only for failed tests (recommended)
    --keep-logs         Keep log files but remove checkpoints
"""

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple
import shutil

# Available datasets for filtering (based on config-name prefixes in README)
AVAILABLE_DATASETS = [
    'swiss_roll',
    'mnist',
    'qm9',
    'local_qm9',
    'qm7',
    'modelnet',
    'md17',
    'oc20',
]


def extract_commands_from_readme(readme_path: str) -> List[Tuple[str, str]]:
    """
    Extract python main.py commands from README.md code blocks and <pre> blocks.

    Returns list of (section_name, command) tuples.
    """
    with open(readme_path, 'r') as f:
        content = f.read()

    commands = []
    section_stack = []  # Track nested sections

    lines = content.split('\n')
    in_code_block = False
    in_pre_block = False
    code_block_content = []

    for line in lines:
        # Track section headers (handle multiple # levels)
        header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
        if header_match:
            level = len(header_match.group(1))
            title = header_match.group(2).strip()
            # Pop sections at same or higher level
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            section_stack.append((level, title))

        current_section = section_stack[-1][1] if section_stack else "Unknown"

        # Track <pre> blocks
        if '<pre>' in line.lower():
            in_pre_block = True
            continue
        if '</pre>' in line.lower():
            in_pre_block = False
            # Process pre block content
            for cmd_line in code_block_content:
                cmd = extract_python_command(cmd_line)
                if cmd:
                    commands.append((get_command_label(cmd), cmd))
            code_block_content = []
            continue

        # Check for inline code blocks: ```python main.py ...```
        inline_match = re.match(r'^```(.+)```$', line.strip())
        if inline_match:
            cmd = extract_python_command(inline_match.group(1))
            if cmd:
                commands.append((get_command_label(cmd), cmd))
            continue

        # Track ``` code blocks (multi-line)
        if line.strip().startswith('```'):
            if in_code_block:
                # End of code block - process content
                for cmd_line in code_block_content:
                    cmd = extract_python_command(cmd_line)
                    if cmd:
                        commands.append((get_command_label(cmd), cmd))
                code_block_content = []
                in_code_block = False
            else:
                # Start of code block - check if there's content after ```
                after_backticks = line.strip()[3:].strip()
                if after_backticks and 'python main.py' in after_backticks:
                    # Content on same line as opening ```
                    cmd = extract_python_command(after_backticks)
                    if cmd:
                        commands.append((get_command_label(cmd), cmd))
                in_code_block = True
            continue

        if in_code_block or in_pre_block:
            code_block_content.append(line)

    return commands


def get_command_label(cmd: str) -> str:
    """Extract a descriptive label from a command based on its config-name or dataset."""
    # Try to extract config-name
    match = re.search(r'--config-name=(\S+)', cmd)
    if match:
        return match.group(1)

    # Try to extract dataset= parameter
    match = re.search(r'dataset=(\S+)', cmd)
    if match:
        return match.group(1)

    # Fallback: extract model if present
    match = re.search(r'model=(\S+)', cmd)
    if match:
        return f"model_{match.group(1)}"

    return "unknown"


def extract_python_command(line: str) -> str:
    """Extract and clean a python main.py command from a line."""
    line = line.strip()

    # Skip empty lines and comments
    if not line or line.startswith('#'):
        return None

    # Must contain python main.py
    if 'python main.py' not in line:
        return None

    # Remove DATA_DIR=... prefix if present
    cmd = re.sub(r'^DATA_DIR=\S*\s*', '', line)

    # Fix malformed commands like "++model.++training" -> "++training"
    cmd = re.sub(r'\+\+\w+\.\+\+', '++', cmd)

    # Clean up multiple spaces
    cmd = re.sub(r'\s+', ' ', cmd).strip()

    return cmd if cmd else None


def modify_command_for_testing(cmd: str, epochs: int, output_dir: str, test_name: str, max_batches: int = None) -> str:
    """
    Modify a command for testing:
    - Set epochs to specified value
    - Disable wandb
    - Set save_dir to output directory
    - Optionally limit batches per epoch (for quick testing)
    """
    # Remove existing epoch settings
    cmd = re.sub(r'\+\+training\.epochs=\d+', '', cmd)

    # Remove existing wandb settings
    cmd = re.sub(r'\+\+training\.use_wandb=(True|False)', '', cmd)

    # Remove existing save_dir settings
    cmd = re.sub(r'\+\+?save_dir=\S+', '', cmd)

    # Remove existing max_batches settings
    cmd = re.sub(r'\+\+?training\.max_batches=\d+', '', cmd)

    # Clean up multiple spaces
    cmd = re.sub(r'\s+', ' ', cmd).strip()

    # Add our test settings
    test_save_dir = os.path.join(output_dir, test_name)
    cmd = f"{cmd} ++training.epochs={epochs} ++training.use_wandb=False +save_dir={test_save_dir}"

    # Add max_batches if specified
    if max_batches is not None:
        cmd = f"{cmd} ++training.max_batches={max_batches}"

    return cmd


def sanitize_name(name: str) -> str:
    """Convert a section name to a valid directory name."""
    # Replace spaces and special chars with underscores
    name = re.sub(r'[^\w\-]', '_', name)
    # Remove multiple underscores
    name = re.sub(r'_+', '_', name)
    # Remove leading/trailing underscores
    name = name.strip('_')
    return name.lower()[:50]  # Limit length


def run_command(cmd: str, cwd: str, log_file: str, timeout: int = 600) -> Tuple[bool, str]:
    """
    Run a command and capture output.

    Returns (success, error_message).
    """
    try:
        with open(log_file, 'w') as f:
            f.write(f"Command: {cmd}\n")
            f.write(f"Working directory: {cwd}\n")
            f.write(f"Started: {datetime.now().isoformat()}\n")
            f.write("=" * 80 + "\n\n")
            f.flush()

            result = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=timeout
            )

            f.write("\n" + "=" * 80 + "\n")
            f.write(f"Finished: {datetime.now().isoformat()}\n")
            f.write(f"Exit code: {result.returncode}\n")

        if result.returncode != 0:
            # Read last 50 lines of log for error message
            with open(log_file, 'r') as f:
                lines = f.readlines()
                error_lines = lines[-50:] if len(lines) > 50 else lines
                error_msg = ''.join(error_lines)
            return False, error_msg

        return True, ""

    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout} seconds"
    except Exception as e:
        return False, str(e)


def main():
    parser = argparse.ArgumentParser(description='Test README.md commands')
    parser.add_argument('--dry-run', action='store_true', help='Print commands without running')
    parser.add_argument('--readme', default='../README.md', help='Path to README.md')
    parser.add_argument('--epochs', type=int, default=1, help='Number of epochs')
    parser.add_argument('--max-batches', type=int, default=5, help='Stop after N batches per epoch (for quick testing)')
    parser.add_argument('--timeout', type=int, default=600, help='Timeout per command in seconds')
    parser.add_argument('--filter', type=str, default=None, help='Only run commands matching this regex')
    parser.add_argument('--datasets', type=str, nargs='+', metavar='DATASET',
                        help=f'Only run tests for specified dataset(s). Available: {", ".join(AVAILABLE_DATASETS)}')
    parser.add_argument('--stop-on-failure', action='store_true', help='Stop immediately when a test fails')

    # Cleanup options (mutually exclusive)
    cleanup_group = parser.add_mutually_exclusive_group()
    cleanup_group.add_argument('--cleanup', action='store_true',
                               help='Remove all outputs after tests complete')
    cleanup_group.add_argument('--keep-failed', action='store_true',
                               help='Keep outputs only for failed tests (recommended for CI)')
    cleanup_group.add_argument('--keep-logs', action='store_true',
                               help='Keep log files but remove checkpoint directories')
    args = parser.parse_args()

    # Check DATA_DIR
    data_dir = os.environ.get('DATA_DIR')
    if not data_dir:
        print("ERROR: DATA_DIR environment variable not set")
        sys.exit(1)

    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(data_dir, 'test_outputs', f'readme_test_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    # Get script directory
    script_dir = Path(__file__).parent.resolve()
    readme_path = (script_dir / args.readme).resolve()

    if not readme_path.exists():
        print(f"ERROR: README not found at {readme_path}")
        sys.exit(1)

    # Extract commands
    print(f"Extracting commands from {readme_path}")
    commands = extract_commands_from_readme(str(readme_path))

    if args.filter:
        filter_re = re.compile(args.filter)
        commands = [(s, c) for s, c in commands if filter_re.search(c) or filter_re.search(s)]

    if args.datasets:
        # Validate dataset names
        invalid = [d for d in args.datasets if d not in AVAILABLE_DATASETS]
        if invalid:
            print(f"ERROR: Unknown dataset(s): {', '.join(invalid)}")
            print(f"Available datasets: {', '.join(AVAILABLE_DATASETS)}")
            sys.exit(1)
        # Filter commands by dataset - match config-name or dataset= patterns
        def matches_dataset(cmd, datasets):
            for ds in datasets:
                # Match --config-name=<dataset>_* or dataset=<dataset>_*
                if re.search(rf'(config-name|dataset)={ds}[_\s]', cmd) or re.search(rf'(config-name|dataset)={ds}$', cmd):
                    return True
            return False
        commands = [(s, c) for s, c in commands if matches_dataset(c, args.datasets)]

    print(f"Found {len(commands)} commands")
    print(f"Output directory: {output_dir}")
    print()

    if args.dry_run:
        print("=" * 80)
        print("DRY RUN - Commands that would be executed:")
        print("=" * 80)
        for i, (section, cmd) in enumerate(commands):
            test_name = f"{i:03d}_{sanitize_name(section)}"
            modified_cmd = modify_command_for_testing(cmd, args.epochs, output_dir, test_name, args.max_batches)
            print(f"\n[{i+1}/{len(commands)}] {section}")
            print(f"  Original: {cmd}")
            print(f"  Modified: {modified_cmd}")
        return

    # Run commands
    results = []
    failed = []

    print("=" * 80)
    print("Running commands...")
    print("=" * 80)

    for i, (section, cmd) in enumerate(commands):
        test_name = f"{i:03d}_{sanitize_name(section)}"
        modified_cmd = modify_command_for_testing(cmd, args.epochs, output_dir, test_name, args.max_batches)
        log_file = os.path.join(output_dir, f"{test_name}.log")

        print(f"\n[{i+1}/{len(commands)}] {section}")
        print(f"  Full command: {modified_cmd}")

        success, error_msg = run_command(modified_cmd, str(script_dir), log_file, args.timeout)

        if success:
            print(f"  Status: PASSED")
            results.append((section, cmd, True, ""))
        else:
            print(f"  Status: FAILED")
            results.append((section, cmd, False, error_msg))
            failed.append((section, cmd, error_msg, log_file))
            if args.stop_on_failure:
                print("\n--stop-on-failure: Stopping after first failure")
                break

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    passed = sum(1 for _, _, success, _ in results if success)
    print(f"\nPassed: {passed}/{len(results)}")
    print(f"Failed: {len(failed)}/{len(results)}")
    print(f"Output directory: {output_dir}")

    if failed:
        print("\n" + "=" * 80)
        print("FAILED COMMANDS")
        print("=" * 80)

        for section, cmd, error_msg, log_file in failed:
            print(f"\n--- {section} ---")
            print(f"Command: {cmd}")
            print(f"Log file: {log_file}")
            print(f"Error (last 20 lines):")
            # Print last 20 lines of error
            error_lines = error_msg.strip().split('\n')
            for line in error_lines[-20:]:
                print(f"  {line}")

    # Write summary file
    summary_file = os.path.join(output_dir, 'summary.txt')
    with open(summary_file, 'w') as f:
        f.write(f"README Command Test Summary\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Passed: {passed}/{len(results)}\n")
        f.write(f"Failed: {len(failed)}/{len(results)}\n\n")

        f.write("=" * 80 + "\n")
        f.write("ALL RESULTS\n")
        f.write("=" * 80 + "\n\n")

        for section, cmd, success, error_msg in results:
            status = "PASSED" if success else "FAILED"
            f.write(f"[{status}] {section}\n")
            f.write(f"  {cmd}\n\n")

        if failed:
            f.write("=" * 80 + "\n")
            f.write("FAILED DETAILS\n")
            f.write("=" * 80 + "\n\n")

            for section, cmd, error_msg, log_file in failed:
                f.write(f"--- {section} ---\n")
                f.write(f"Command: {cmd}\n")
                f.write(f"Log file: {log_file}\n")
                f.write(f"Error:\n{error_msg}\n\n")

    print(f"\nSummary written to: {summary_file}")

    # Cleanup based on options
    if args.cleanup or args.keep_failed or args.keep_logs:
        print("\n" + "=" * 80)
        print("CLEANUP")
        print("=" * 80)

        failed_test_names = set()
        for i, (section, cmd, success, _) in enumerate(results):
            if not success:
                failed_test_names.add(f"{i:03d}_{sanitize_name(section)}")

        if args.cleanup:
            # Remove entire output directory
            print(f"Removing all outputs: {output_dir}")
            shutil.rmtree(output_dir)
            print("Cleanup complete.")

        elif args.keep_failed:
            # Keep only failed test outputs
            for i, (section, cmd, success, _) in enumerate(results):
                test_name = f"{i:03d}_{sanitize_name(section)}"
                if success:
                    # Remove log file for passed tests
                    log_file = os.path.join(output_dir, f"{test_name}.log")
                    if os.path.exists(log_file):
                        os.remove(log_file)
                    # Remove checkpoint directory for passed tests
                    checkpoint_dir = os.path.join(output_dir, test_name)
                    if os.path.exists(checkpoint_dir):
                        shutil.rmtree(checkpoint_dir)

            # Also clean up checkpoint directories in DATA_DIR/checkpoints
            checkpoints_base = os.path.join(data_dir, 'checkpoints', 'results')
            if os.path.exists(checkpoints_base):
                for i, (section, cmd, success, _) in enumerate(results):
                    if success:
                        test_name = f"{i:03d}_{sanitize_name(section)}"
                        checkpoint_subdir = os.path.join(checkpoints_base, test_name)
                        if os.path.exists(checkpoint_subdir):
                            shutil.rmtree(checkpoint_subdir)

            if failed:
                print(f"Kept outputs for {len(failed)} failed test(s)")
            else:
                # All passed, remove entire directory
                print("All tests passed. Removing output directory.")
                shutil.rmtree(output_dir)
            print("Cleanup complete.")

        elif args.keep_logs:
            # Keep logs but remove checkpoint directories
            # Remove checkpoint directories in output_dir
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path)

            # Also clean up checkpoint directories in DATA_DIR/checkpoints
            checkpoints_base = os.path.join(data_dir, 'checkpoints', 'results')
            if os.path.exists(checkpoints_base):
                for i, (section, _, _, _) in enumerate(results):
                    test_name = f"{i:03d}_{sanitize_name(section)}"
                    checkpoint_subdir = os.path.join(checkpoints_base, test_name)
                    if os.path.exists(checkpoint_subdir):
                        shutil.rmtree(checkpoint_subdir)

            print(f"Kept log files, removed checkpoint directories")
            print("Cleanup complete.")

    # Exit with error code if any failed
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
