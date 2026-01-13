import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional, List, Dict
from pydantic import Field

from app.tool.base import BaseTool


class HospitalDataLoader(BaseTool):
    name: str = "hospital_data_loader"
    description: str = "Load hospital data from CSV or Excel files for analysis."

    def execute(self, file_path: str) -> str:
        """
        Load data from a file and return a preview info.
        """
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            elif file_path.endswith((".xls", ".xlsx")):
                df = pd.read_excel(file_path)
            else:
                return "Error: Unsupported file format. Please use CSV or Excel."

            # Save to a temporary global or session state in a real app,
            # here we just return the summary for the context.
            # ideally, we would return a handle or partial data.

            info = []
            info.append(
                f"Loaded data with {df.shape[0]} rows and {df.shape[1]} columns."
            )
            info.append("Columns: " + ", ".join(df.columns.tolist()))
            info.append("First 3 rows:\n" + df.head(3).to_markdown())

            return "\n".join(info)
        except Exception as e:
            return f"Error loading data: {str(e)}"


class DataSummarizer(BaseTool):
    name: str = "data_summarizer"
    description: str = "Generate descriptive statistics for the loaded dataset."

    def execute(self, file_path: str) -> str:
        """
        Generate stats for the file.
        Note: In a stateful agent, we might not need to reload, but for simplicity we load again.
        """
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            elif file_path.endswith((".xls", ".xlsx")):
                df = pd.read_excel(file_path)
            else:
                return "Error: Unsupported file format."

            desc = df.describe().to_markdown()
            return f"Descriptive Statistics:\n{desc}"
        except Exception as e:
            return f"Error analyzing data: {str(e)}"


class ChartGenerator(BaseTool):
    name: str = "chart_generator"
    description: str = (
        "Generate charts (histogram, boxplot, scatter) from data and save as image files."
    )

    def execute(
        self,
        file_path: str,
        chart_type: str,
        x_column: str,
        y_column: Optional[str] = None,
        output_filename: str = "chart.png",
    ) -> str:
        """
        Generates a chart and saves it to 'assets/figures'.
        chart_type: 'histogram', 'boxplot', 'scatter', 'bar'
        """
        try:
            if file_path.endswith(".csv"):
                df = pd.read_csv(file_path)
            elif file_path.endswith((".xls", ".xlsx")):
                df = pd.read_excel(file_path)
            else:
                return "Error: Unsupported file format."

            # Ensure assets/figures exists
            figures_dir = os.path.join("assets", "figures")
            os.makedirs(figures_dir, exist_ok=True)
            output_path = os.path.join(figures_dir, output_filename)

            plt.figure(figsize=(10, 6))
            sns.set_theme(style="whitegrid")

            if chart_type == "histogram":
                sns.histplot(data=df, x=x_column, kde=True)
                plt.title(f"Distribution of {x_column}")
            elif chart_type == "boxplot":
                sns.boxplot(data=df, x=x_column, y=y_column)
                plt.title(f"{y_column} by {x_column}")
            elif chart_type == "scatter":
                if not y_column:
                    return "Error: y_column required for scatter plot."
                sns.scatterplot(data=df, x=x_column, y=y_column)
                plt.title(f"{x_column} vs {y_column}")
            elif chart_type == "bar":
                sns.barplot(data=df, x=x_column, y=y_column)
                plt.title(f"{y_column} by {x_column}")
            else:
                return f"Error: Unsupported chart type '{chart_type}'"

            plt.tight_layout()
            plt.savefig(output_path)
            plt.close()

            return f"Chart saved to {output_path}"
        except Exception as e:
            return f"Error generating chart: {str(e)}"
