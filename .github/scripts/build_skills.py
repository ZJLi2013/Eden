"""Bundle the workflow files selected by MANIFEST.in without maintaining a second copy."""

from pathlib import Path

from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """Preserve checkout-relative references inside the wheel's read-only workflow bundle."""

    def run(self):
        super().run()
        if self.editable_mode:
            return
        resources = Path(self.build_lib) / "eden/resources"
        self.mkpath(str(resources))
        # Registry introspection requires Eden's runtime dependencies. Ship the checked index
        # directly so isolated builds only need setuptools.
        index = Path(".agents/term_catalog.md")
        self.copy_file(str(index), str(resources / index.name))
        for filename in self.get_finalized_command("egg_info").filelist.files:
            source = Path(filename)
            if source != index and source.parts[0] in {".agents", "docs", "examples"}:
                target = resources / "workflows" / source
                self.mkpath(str(target.parent))
                self.copy_file(filename, str(target))
