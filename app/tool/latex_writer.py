import os
import subprocess

from app.tool.base import BaseTool


class LatexWriter(BaseTool):
    name: str = "latex_writer"
    description: str = "Write LaTeX content to a file and compile it to PDF."

    def execute(self, content: str, filename: str = "paper.tex") -> str:
        """
        Saves latex content and attempts to compile.
        """
        # Ensure workspace/output exists
        output_dir = "workspace/output"
        os.makedirs(output_dir, exist_ok=True)

        file_path = os.path.join(output_dir, filename)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)

            # Try to compile with pdflatex
            # This requires a system installation of TeX Live or MiKTeX
            # We run it twice to resolve references
            try:
                # First pass
                subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", filename],
                    cwd=output_dir,
                    capture_output=True,
                    check=False,
                )
                # Second pass (for refs)
                result = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", filename],
                    cwd=output_dir,
                    capture_output=True,
                    check=False,
                )

                pdf_file = filename.replace(".tex", ".pdf")
                if os.path.exists(os.path.join(output_dir, pdf_file)):
                    return f"Successfully wrote {filename} and compiled to {pdf_file}."
                else:
                    return f"Wrote {filename}, but PDF compilation failed. Log: {result.stdout.decode()[:200]}..."
            except FileNotFoundError:
                return f"Wrote {filename}. (pdflatex not found, skipped compilation)"

        except Exception as e:
            return f"Error writing/compiling Latex: {str(e)}"
