import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
import sys

# Import the modules from the uploaded file
# Assuming the file is named book_analysis_cli.py in the same directory
from book_analysis_cli import (
    BookRepository,
    BookService,
    VisualizerContext,
    MatplotlibLinePlot,
    MatplotlibBarPlot,
    MatplotlibPiePlot,
    PlotlyBarPlot,
    BookAnalysisApp,
    ConsoleView
)

# Fixtures (Setup Data)


@pytest.fixture
def sample_df():
    """Creates a small, deterministic DataFrame for testing calculations."""
    data = {
        'publication date': [2020, 2020, 2021, 2021, 2021],
        'language': ['eng', 'eng', 'eng', 'spa', 'fra'],
        'author': ['Author A', 'Author A', 'Author B', 'Author B', 'Author C'],
        'ISBN': ['123', None, '456', None, '789'],
        'book publisher': ['Pub X', 'Pub X', 'Pub Y', 'Pub Y', 'Pub Z']
    }
    return pd.DataFrame(data)

@pytest.fixture
def mock_repo(sample_df):
    """Mocks the BookRepository to return the sample_df directly."""
    repo = MagicMock(spec=BookRepository)
    repo.get_data.return_value = sample_df
    return repo

@pytest.fixture
def book_service(mock_repo):
    """Creates a real BookService instance with a mocked repository."""
    return BookService(mock_repo)


# 1. Tests for Data Layer (BookRepository)

class TestBookRepository:
    
    @patch('pandas.read_csv')
    def test_init_success(self, mock_read_csv, sample_df):
        """Test that data loads correctly when file exists."""
        mock_read_csv.return_value = sample_df
        
        repo = BookRepository("dummy.csv")
        
        mock_read_csv.assert_called_once_with("dummy.csv")
        pd.testing.assert_frame_equal(repo.get_data(), sample_df)

    @patch('pandas.read_csv')
    def test_init_file_not_found(self, mock_read_csv):
        """Test that repository handles missing file gracefully."""
        mock_read_csv.side_effect = FileNotFoundError
        
        repo = BookRepository("nonexistent.csv")
        
        assert repo.get_data().empty
        assert isinstance(repo.get_data(), pd.DataFrame)


# 2. Tests for Service Layer (BookService)
class TestBookService:

    def test_get_total_books(self, book_service):
        assert book_service.get_total_books() == 5

    def test_get_books_per_year(self, book_service):
        result = book_service.get_books_per_year()
        assert result[2020] == 2
        assert result[2021] == 3

    def test_get_language_counts(self, book_service):
        result = book_service.get_language_counts()
        assert result['eng'] == 3
        assert result['spa'] == 1
        assert result['fra'] == 1

    def test_get_top_authors(self, book_service):
        # Should return top n authors. Author A and B have 2, C has 1.
        result = book_service.get_top_authors(2)
        assert len(result) == 2
        assert 'Author A' in result
        assert 'Author B' in result

    def test_get_missing_isbn_count(self, book_service):
        assert book_service.get_missing_isbn_count() == 2

    def test_get_missing_isbn_percentage(self, book_service):
        # 2 missing out of 5 total = 40.0%
        assert book_service.get_missing_isbn_percentage() == 40.0

    def test_get_missing_isbn_percentage_empty_df(self):
        """Edge case: Division by zero prevention."""
        empty_repo = MagicMock()
        empty_repo.get_data.return_value = pd.DataFrame({'ISBN': []})
        service = BookService(empty_repo)
        
        assert service.get_missing_isbn_percentage() == 0.0

    def test_get_books_per_year_by_language(self, book_service):
        result = book_service.get_books_per_year_by_language()
        # Columns should be 'publication date', 'language', 'counts'
        assert list(result.columns) == ['publication date', 'language', 'counts']
        # 2020 eng should be 2
        row_2020_eng = result[
            (result['publication date'] == 2020) & (result['language'] == 'eng')
        ]
        assert row_2020_eng['counts'].values[0] == 2

    def test_get_unique_publishers_count(self, book_service):
        assert book_service.get_unique_publishers_count() == 3  # X, Y, Z


# 3. Tests for Visualization Layer (Strategies)
class TestPlotStrategies:
    """
    We verify that the plotting libraries are CALLED, 
    but we do not actually render plots (mocking plt and px).
    """

    @patch('book_analysis_cli.plt')
    def test_matplotlib_line_plot(self, mock_plt):
        strategy = MatplotlibLinePlot()
        data = pd.Series([10, 20], index=[2020, 2021])
        
        strategy.plot(data, "Test Title", xlabel="X", ylabel="Y")
        
        mock_plt.figure.assert_called()
        mock_plt.plot.assert_called()
        mock_plt.show.assert_called_once()

    @patch('book_analysis_cli.plt')
    def test_matplotlib_bar_plot(self, mock_plt):
        strategy = MatplotlibBarPlot()
        data = pd.Series([5], index=['A'])

        # Test vertical
        strategy.plot(data, "Bar Title")
        mock_plt.bar.assert_called()
        
        # Test horizontal
        strategy.plot(data, "Bar Title H", orientation='horizontal')
        mock_plt.barh.assert_called()

    @patch('book_analysis_cli.plt')
    def test_matplotlib_pie_plot(self, mock_plt):
        strategy = MatplotlibPiePlot()
        
        # Test with List
        strategy.plot([10, 20], "Pie Title", labels=['A', 'B'])
        mock_plt.pie.assert_called()
        
        # Test with Series
        mock_plt.reset_mock()
        series_data = pd.Series([30], index=['C'])
        strategy.plot(series_data, "Pie Series")
        mock_plt.pie.assert_called()

    @patch('book_analysis_cli.px')
    def test_plotly_bar_plot(self, mock_px):
        strategy = PlotlyBarPlot()
        df = pd.DataFrame({'x': [1], 'y': [2], 'c': ['red']})
        
        # Mock the figure object returned by px.bar
        mock_fig = MagicMock()
        mock_px.bar.return_value = mock_fig
        
        strategy.plot(df, "Plotly Title", x='x', y='y', color_col='c')
        
        mock_px.bar.assert_called_once()
        mock_fig.show.assert_called_once()

    def test_visualizer_context(self):
        """Ensure context switches strategies correctly."""
        mock_strategy_a = MagicMock()
        mock_strategy_b = MagicMock()
        
        context = VisualizerContext(mock_strategy_a)
        context.execute_plot("data", "Title")
        mock_strategy_a.plot.assert_called_with("data", "Title")
        
        context.set_strategy(mock_strategy_b)
        context.execute_plot("data2", "Title2")
        mock_strategy_b.plot.assert_called_with("data2", "Title2")


# 4. Tests for Application Facade (Integration)

class TestBookAnalysisApp:
    
    @pytest.fixture
    def app(self, sample_df):
        """Creates an app instance with mocked repository to avoid loading file."""
        with patch('book_analysis_cli.BookRepository') as MockRepo:
            # Configure the mock repository to return our sample DataFrame
            MockRepo.return_value.get_data.return_value = sample_df
            app = BookAnalysisApp("dummy_path.csv")
            # Also patch the internal service to ensure it uses the sample data
            # (Though Facade does this, explicit mocking ensures isolation)
            app.service.df = sample_df 
            return app

    def test_show_total_books_output(self, app, capsys):
        """Test console output using pytest's capsys fixture."""
        app.show_total_books()
        captured = capsys.readouterr()
        assert "Total number of books: 5" in captured.out

    def test_show_missing_isbn_stats(self, app, capsys):
        app.show_missing_isbn_stats()
        captured = capsys.readouterr()
        assert "Count: 2" in captured.out
        assert "Percentage: 40.00%" in captured.out

    @patch('book_analysis_cli.MatplotlibBarPlot.plot')
    def test_plot_top_authors_bar(self, mock_plot, app):
        """Test that calling the app method triggers the correct strategy."""
        app.plot_top_authors_bar(n=3)
        assert isinstance(app.plotter._strategy, MatplotlibBarPlot)
        mock_plot.assert_called_once()

    @patch('book_analysis_cli.PlotlyBarPlot.plot')
    def test_plot_interactive(self, mock_plot, app):
        """Test interaction with Plotly strategy."""
        app.plot_books_per_year_by_language_interactive()
        assert isinstance(app.plotter._strategy, PlotlyBarPlot)
        mock_plot.assert_called_once()


# 5. Tests for Console View

def test_console_view_print_header(capsys):
    ConsoleView.print_header("Test Header")
    captured = capsys.readouterr()
    assert "--------------- Test Header ---------------" in captured.out

def test_console_view_print_kv_pair(capsys):
    ConsoleView.print_kv_pair("Key", "Value")
    captured = capsys.readouterr()
    assert "Key: Value" in captured.out
