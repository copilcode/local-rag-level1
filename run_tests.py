#!/usr/bin/env python3
"""
Comprehensive test runner for Intelligent Document Assistant

This script provides various options for running tests with different configurations.
"""

import argparse
import subprocess
import sys
import os
from typing import List, Optional


class TestRunner:
    """Test runner with various configuration options"""
    
    def __init__(self):
        self.base_command = ["python", "-m", "pytest"]
        
    def run_command(self, command: List[str], description: str) -> bool:
        """Run a command and return success status"""
        print(f"\n🚀 {description}")
        print(f"Command: {' '.join(command)}")
        print("=" * 60)
        
        try:
            result = subprocess.run(command, check=True)
            print(f"✅ {description} - SUCCESS")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ {description} - FAILED (exit code: {e.returncode})")
            return False
        except Exception as e:
            print(f"❌ {description} - ERROR: {str(e)}")
            return False

    def run_unit_tests(self, verbose: bool = True, coverage: bool = False) -> bool:
        """Run unit tests"""
        command = self.base_command + ["tests/unit/"]
        
        if verbose:
            command.append("-v")
        
        if coverage:
            command.extend(["--cov=src", "--cov-report=term-missing"])
            
        return self.run_command(command, "Running unit tests")

    def run_integration_tests(self, verbose: bool = True) -> bool:
        """Run integration tests"""
        command = self.base_command + ["tests/integration/", "-m", "integration"]
        
        if verbose:
            command.append("-v")
            
        return self.run_command(command, "Running integration tests")

    def run_all_tests(self, verbose: bool = True, coverage: bool = False) -> bool:
        """Run all tests"""
        command = self.base_command + ["tests/"]
        
        if verbose:
            command.append("-v")
        
        if coverage:
            command.extend([
                "--cov=src", 
                "--cov-report=term-missing",
                "--cov-report=html:htmlcov"
            ])
            
        return self.run_command(command, "Running all tests")

    def run_slow_tests(self, verbose: bool = True) -> bool:
        """Run slow/performance tests"""
        command = self.base_command + ["tests/", "-m", "slow"]
        
        if verbose:
            command.append("-v")
            
        return self.run_command(command, "Running slow tests")

    def run_quick_tests(self) -> bool:
        """Run quick tests (unit tests only, fail fast)"""
        command = self.base_command + [
            "tests/unit/", 
            "-v", 
            "-x",  # Stop on first failure
            "--tb=short",  # Short traceback format
            "-m", "not slow"  # Exclude slow tests
        ]
        
        return self.run_command(command, "Running quick tests")

    def run_specific_test(self, test_path: str, verbose: bool = True) -> bool:
        """Run a specific test file or directory"""
        command = self.base_command + [test_path]
        
        if verbose:
            command.append("-v")
            
        return self.run_command(command, f"Running specific test: {test_path}")

    def run_tests_by_marker(self, marker: str, verbose: bool = True) -> bool:
        """Run tests by marker"""
        command = self.base_command + ["tests/", "-m", marker]
        
        if verbose:
            command.append("-v")
            
        return self.run_command(command, f"Running tests with marker: {marker}")

    def run_linting(self) -> bool:
        """Run linting checks"""
        commands = [
            (["flake8", "src/", "tests/", "applications/", 
              "--max-line-length=100", "--ignore=E203,W503"], "Flake8 linting"),
            (["black", "--check", "src/", "tests/", "applications/", 
              "--line-length=100"], "Black format checking"),
            (["isort", "--check-only", "src/", "tests/", "applications/", 
              "--profile=black"], "Import sorting check")
        ]
        
        all_passed = True
        for command, description in commands:
            if not self.run_command(command, description):
                all_passed = False
                
        return all_passed

    def run_type_checking(self) -> bool:
        """Run type checking"""
        command = ["mypy", "src/", "--ignore-missing-imports", 
                  "--disable-error-code=import"]
        return self.run_command(command, "MyPy type checking")

    def run_full_ci_suite(self) -> bool:
        """Run complete CI test suite"""
        print("\n🎯 Running Full CI Test Suite")
        print("=" * 60)
        
        all_passed = True
        
        # Run linting
        if not self.run_linting():
            all_passed = False
            
        # Run type checking  
        if not self.run_type_checking():
            all_passed = False
            
        # Run all tests with coverage
        if not self.run_all_tests(verbose=True, coverage=True):
            all_passed = False
            
        if all_passed:
            print("\n🎉 All CI checks passed!")
        else:
            print("\n💥 Some CI checks failed!")
            
        return all_passed

    def show_coverage_report(self) -> bool:
        """Generate and show coverage report"""
        command = self.base_command + [
            "tests/",
            "--cov=src",
            "--cov-report=html:htmlcov",
            "--cov-report=term-missing",
            "--cov-report=xml"
        ]
        
        success = self.run_command(command, "Generating coverage report")
        
        if success:
            print("\n📊 Coverage report generated!")
            print("- HTML report: htmlcov/index.html")
            print("- XML report: coverage.xml")
            
        return success

    def cleanup_test_artifacts(self) -> bool:
        """Clean up test artifacts and cache files"""
        cleanup_commands = [
            ["find", ".", "-name", "*.pyc", "-delete"],
            ["find", ".", "-name", "__pycache__", "-type", "d", "-exec", "rm", "-rf", "{}", "+"],
            ["rm", "-rf", ".pytest_cache"],
            ["rm", "-rf", "htmlcov"],
            ["rm", "-f", ".coverage"],
            ["rm", "-f", "coverage.xml"]
        ]
        
        print("\n🧹 Cleaning up test artifacts...")
        
        for command in cleanup_commands:
            try:
                subprocess.run(command, check=False, capture_output=True)
            except Exception:
                pass  # Ignore cleanup errors
                
        print("✅ Cleanup complete!")
        return True


def main():
    """Main test runner CLI"""
    parser = argparse.ArgumentParser(
        description="Test runner for Intelligent Document Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_tests.py --unit                    # Run unit tests
  python run_tests.py --integration             # Run integration tests  
  python run_tests.py --all --coverage          # Run all tests with coverage
  python run_tests.py --quick                   # Run quick tests (fail fast)
  python run_tests.py --ci                      # Run full CI suite
  python run_tests.py --specific tests/unit/core/  # Run specific test directory
  python run_tests.py --marker slow             # Run tests with 'slow' marker
  python run_tests.py --lint                    # Run linting checks
  python run_tests.py --coverage-report         # Generate coverage report
        """
    )
    
    # Test type options
    parser.add_argument("--unit", action="store_true", help="Run unit tests")
    parser.add_argument("--integration", action="store_true", help="Run integration tests")
    parser.add_argument("--all", action="store_true", help="Run all tests")
    parser.add_argument("--slow", action="store_true", help="Run slow tests")
    parser.add_argument("--quick", action="store_true", help="Run quick tests (fail fast)")
    parser.add_argument("--ci", action="store_true", help="Run full CI suite")
    
    # Specific test options
    parser.add_argument("--specific", type=str, help="Run specific test file or directory")
    parser.add_argument("--marker", type=str, help="Run tests with specific marker")
    
    # Quality checks
    parser.add_argument("--lint", action="store_true", help="Run linting checks")
    parser.add_argument("--type-check", action="store_true", help="Run type checking")
    
    # Reporting
    parser.add_argument("--coverage", action="store_true", help="Enable coverage reporting")
    parser.add_argument("--coverage-report", action="store_true", help="Generate coverage report")
    
    # Options
    parser.add_argument("--quiet", action="store_true", help="Reduce verbosity")
    parser.add_argument("--cleanup", action="store_true", help="Clean up test artifacts")
    
    args = parser.parse_args()
    
    # If no specific action is specified, show help
    if not any([args.unit, args.integration, args.all, args.slow, args.quick, 
                args.ci, args.specific, args.marker, args.lint, args.type_check, 
                args.coverage_report, args.cleanup]):
        parser.print_help()
        return 0
    
    runner = TestRunner()
    verbose = not args.quiet
    success = True
    
    # Cleanup first if requested
    if args.cleanup:
        runner.cleanup_test_artifacts()
    
    # Run requested tests/checks
    if args.unit:
        success &= runner.run_unit_tests(verbose=verbose, coverage=args.coverage)
        
    if args.integration:
        success &= runner.run_integration_tests(verbose=verbose)
        
    if args.all:
        success &= runner.run_all_tests(verbose=verbose, coverage=args.coverage)
        
    if args.slow:
        success &= runner.run_slow_tests(verbose=verbose)
        
    if args.quick:
        success &= runner.run_quick_tests()
        
    if args.ci:
        success &= runner.run_full_ci_suite()
        
    if args.specific:
        success &= runner.run_specific_test(args.specific, verbose=verbose)
        
    if args.marker:
        success &= runner.run_tests_by_marker(args.marker, verbose=verbose)
        
    if args.lint:
        success &= runner.run_linting()
        
    if args.type_check:
        success &= runner.run_type_checking()
        
    if args.coverage_report:
        success &= runner.show_coverage_report()
    
    # Final status
    if success:
        print("\n🎉 All requested operations completed successfully!")
        return 0
    else:
        print("\n💥 Some operations failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())