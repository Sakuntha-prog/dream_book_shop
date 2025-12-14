import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


# Data Layer (Single Responsibility Principle)

class BookRepository:
    """
    Responsible ONLY for loading and holding the data.
    Fixes the performance issue where the CSV was reloaded for every function call.
    """
    def __init__(self, dataset_path: str):
        try:
            # Clean Code: Error handling for file operations
            self._df = pd.read_csv(dataset_path)
            print(f"Data loaded successfully. Rows: {len(self._df)}")
        except FileNotFoundError:
            print(f"Error: File not found at {dataset_path}")
            self._df = pd.DataFrame()

    def get_data(self) -> pd.DataFrame:
        return self._df


# Service Layer (Business Logic)
class BookService:
    """
    Responsible ONLY for calculations and data transformations.
    It does not know about printing or plotting.
    """
    def __init__(self, repository: BookRepository):
        self.df = repository.get_data()

    def get_total_books(self) -> int:
        return len(self.df)

    def get_books_per_year(self) -> pd.Series:
        return self.df['publication date'].value_counts().sort_index()

    def get_language_counts(self) -> pd.Series:
        return self.df['language'].value_counts()

    def get_top_authors(self, top_n: int = 5) -> pd.Series:
        return self.df['author'].value_counts().head(top_n)

    def get_missing_isbn_count(self) -> int:
        return self.df['ISBN'].isnull().sum()

    def get_missing_isbn_percentage(self) -> float:
        # Clean Code: Avoid division by zero
        total = self.get_total_books()
        if total == 0: return 0.0
        return (self.get_missing_isbn_count() / total) * 100

    def get_books_per_year_by_language(self) -> pd.DataFrame:
        return self.df.groupby(['publication date', 'language']).size().reset_index(name='counts')
    
    def get_publisher_counts(self) -> pd.Series:
        return self.df['book publisher'].value_counts()
    
    def get_unique_publishers_count(self) -> int:
        return self.df['book publisher'].nunique()


# Visualization Layer (Strategy Pattern)
class PlotStrategy(ABC):
    """
    Design Pattern - Strategy Pattern Interface.
    Defines a common interface for all plotting algorithms.
    """
    @abstractmethod
    def plot(self, data: Any, title: str, **kwargs):
        pass

class MatplotlibLinePlot(PlotStrategy):
    """Concrete Strategy for Matplotlib Line Charts"""
    def plot(self, data: pd.Series, title: str, **kwargs):
        plt.figure(figsize=(10, 5))
        plt.plot(data.index, data.values, marker='o')
        plt.title(title)
        plt.xlabel(kwargs.get('xlabel', 'X-Axis'))
        plt.ylabel(kwargs.get('ylabel', 'Y-Axis'))
        plt.grid(True)
        plt.show()

class MatplotlibBarPlot(PlotStrategy):
    """Concrete Strategy for Matplotlib Bar Charts"""
    def plot(self, data: pd.Series, title: str, **kwargs):
        plt.figure(figsize=(10, kwargs.get('height', 5)))
        # Clean Code: Flexible orientation check
        if kwargs.get('orientation') == 'horizontal':
            plt.barh(data.index, data.values, color=kwargs.get('color', 'skyblue'))
        else:
            plt.bar(data.index, data.values, color=kwargs.get('color', 'lightgreen'))
            plt.xticks(rotation=45)
        
        plt.title(title)
        plt.xlabel(kwargs.get('xlabel', 'Category'))
        plt.ylabel(kwargs.get('ylabel', 'Count'))
        plt.show()

class MatplotlibPiePlot(PlotStrategy):
    """Concrete Strategy for Matplotlib Pie Charts"""
    def plot(self, data: Any, title: str, **kwargs):
        # Handling slightly different data structures for Pie charts
        if isinstance(data, list):
             # For custom lists like [missing, present]
            plt.figure(figsize=(8, 8))
            plt.pie(data, labels=kwargs.get('labels'), autopct='%1.1f%%', startangle=140)
        else:
            # For pandas Series
            plt.figure(figsize=(10, 5))
            plt.pie(data, labels=data.index, autopct='%1.1f%%', startangle=140)
            
        plt.title(title)
        plt.show()

class PlotlyBarPlot(PlotStrategy):
    """Concrete Strategy for Plotly Charts"""
    def plot(self, data: pd.DataFrame, title: str, **kwargs):
        fig = px.bar(
            data, 
            x=kwargs.get('x'), 
            y=kwargs.get('y'), 
            color=kwargs.get('color_col'), 
            title=title
        )
        fig.show()

class VisualizerContext:
    """
    Context for the Strategy Pattern.
    Allows swapping plotting logic at runtime.
    """
    def __init__(self, strategy: PlotStrategy):
        self._strategy = strategy

    def set_strategy(self, strategy: PlotStrategy):
        self._strategy = strategy

    def execute_plot(self, data, title, **kwargs):
        self._strategy.plot(data, title, **kwargs)

# Presentation Layer (View)
class ConsoleView:
    """
    Responsible ONLY for formatting and printing text to the console.
    """
    @staticmethod
    def print_header(message: str):
        print("\n")
        print(f"--------------- {message} ---------------")

    @staticmethod
    def print_kv_pair(key: str, value: Any):
        print(f"{key}: {value}")

    @staticmethod
    def print_series(data: pd.Series, label_format: str):
        for index, value in data.items():
            print(label_format.format(key=index, value=value))


# Application Facade (Design Pattern: Facade)

class BookAnalysisApp:
    """
    Design Pattern - Facade Pattern.
    Provides a simplified interface to the client.
    Coordinates the Repository, Service, View, and Visualizer.
    """
    def __init__(self, filepath: str):
        # Composition root - wiring dependencies
        self.repo = BookRepository(filepath)
        self.service = BookService(self.repo)
        self.view = ConsoleView()
        # Initialize with a default strategy, though it will change per method
        self.plotter = VisualizerContext(MatplotlibLinePlot())

    #  Text Analysis Methods

    def show_total_books(self):
        self.view.print_header("Calculating total number of books")
        self.view.print_kv_pair("Total number of books", self.service.get_total_books())

    def show_books_per_year(self):
        self.view.print_header("Analyzing number of books published per year")
        data = self.service.get_books_per_year()
        self.view.print_series(data, "Year {key}: {value} books published")

    def show_language_distribution(self):
        self.view.print_header("Analyzing language distribution")
        data = self.service.get_language_counts()
        self.view.print_series(data, "Language {key}: {value} books")

    def show_top_authors(self, n=5):
        self.view.print_header(f"Identifying top {n} authors")
        data = self.service.get_top_authors(n)
        self.view.print_series(data, "Author {key}: {value} books")

    def show_missing_isbn_stats(self):
        self.view.print_header("Missing ISBN Statistics")
        self.view.print_kv_pair("Count", self.service.get_missing_isbn_count())
        self.view.print_kv_pair("Percentage", f"{self.service.get_missing_isbn_percentage():.2f}%")

    def show_books_per_year_by_language_text(self):
        self.view.print_header("Books published per year by language")
        # Accessing the raw groupby series for text output
        data = self.service.df.groupby(['publication date', 'language']).size()
        for (year, lang), count in data.items():
            print(f"Year {year}, Language {lang}: {count} books published")

    def show_publisher_stats(self):
        self.view.print_header("Publisher Statistics")
        self.view.print_kv_pair("Total Unique Publishers", self.service.get_unique_publishers_count())
        # Listing all publishers per request
        data = self.service.get_publisher_counts()
        self.view.print_series(data, "Publisher {key}: {value} books published")

    #  Plotting Methods (Delegating to Strategy) 

    def plot_books_per_year(self):
        data = self.service.get_books_per_year()
        self.plotter.set_strategy(MatplotlibLinePlot())
        self.plotter.execute_plot(data, "Number of Books Published Per Year", xlabel="Year", ylabel="Count")

    def plot_top_authors_pie(self, n=5):
        data = self.service.get_top_authors(n)
        self.plotter.set_strategy(MatplotlibPiePlot())
        self.plotter.execute_plot(data, f"Top {n} Authors with Most Books")

    def plot_top_authors_bar(self, n=5):
        data = self.service.get_top_authors(n)
        self.plotter.set_strategy(MatplotlibBarPlot())
        self.plotter.execute_plot(data, f"Top {n} Authors", xlabel="Authors", ylabel="Books")

    def plot_language_distribution_bar(self):
        data = self.service.get_language_counts()
        self.plotter.set_strategy(MatplotlibBarPlot())
        self.plotter.execute_plot(
            data, 
            "Language Distribution", 
            orientation="horizontal", 
            height=12, 
            color="skyblue",
            xlabel="Count"
        )
    
    def plot_language_distribution_pie(self):
        data = self.service.get_language_counts()
        self.plotter.set_strategy(MatplotlibPiePlot())
        self.plotter.execute_plot(data, "Language Distribution of Books")

    def plot_missing_isbn_pie(self):
        missing = self.service.get_missing_isbn_count()
        present = self.service.get_total_books() - missing
        self.plotter.set_strategy(MatplotlibPiePlot())
        self.plotter.execute_plot(
            [missing, present], 
            "Percentage of Books with Missing ISBN", 
            labels=['Missing ISBN', 'Present ISBN']
        )

    def plot_books_per_year_by_language_interactive(self):
        data = self.service.get_books_per_year_by_language()
        self.plotter.set_strategy(PlotlyBarPlot())
        self.plotter.execute_plot(
            data, 
            "Books Published Per Year by Language", 
            x='publication date', 
            y='counts', 
            color_col='language'
        )

# Main Execution

if __name__ == "__main__":
    # Clean Code: Using the Facade ensures we only load the CSV ONCE.
    # The original code loaded it 10+ times (once per method call).
    
    app = BookAnalysisApp("DataSet_Books.csv")

    # 1. Number of books
    app.show_total_books()

    # 2. Books published per year
    app.show_books_per_year()
    app.plot_books_per_year()

    # 3. Top Authors
    app.show_top_authors()
    app.plot_top_authors_pie()
    app.plot_top_authors_bar()

    # 4. Language Distribution
    app.show_language_distribution()
    app.plot_language_distribution_pie() # Added to match original feature set
    app.plot_language_distribution_bar()

    # 5 & 6. Missing ISBN
    app.show_missing_isbn_stats()
    app.plot_missing_isbn_pie()

    # 7. Books per year by language
    app.show_books_per_year_by_language_text()
    app.plot_books_per_year_by_language_interactive()

    # 8. Publisher Stats
    app.show_publisher_stats()

