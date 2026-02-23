"""Data visualization components."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, Dict, Any, List, Tuple

MONTH_NAMES = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
               7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}


class DataVisualizer:
    """Creates visualizations from data."""
    
    def __init__(self, theme: str = "plotly"):
        """Initialize visualizer with theme."""
        self.theme = theme

    # ------------------------------------------------------------------
    # Smart column selection helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _col_label(col: str) -> str:
        """
        Strip Power BI table prefix from column names like 'Sales[Revenue]' → 'Revenue'.
        Works with any dataset — no hardcoded names.
        """
        if "[" in col and col.endswith("]"):
            return col[col.index("[") + 1:-1]
        return col

    def _classify_numeric(self, df: pd.DataFrame):
        """
        Classify numeric columns as dimension or metric using statistical heuristics.
        No column-name keywords — works for any dataset.

        A numeric column is a DIMENSION (good for x-axis) if:
          - Low cardinality: unique values ≤ min(50, rows × 0.4)
          - Small absolute values: max ≤ 10 000  (codes, ranks, years, month numbers)

        Everything else is a METRIC (good for y-axis).
        """
        numeric_cols = list(df.select_dtypes(include=["number"]).columns)
        n = max(len(df), 1)
        dim_threshold_unique = min(50, n * 0.4)

        dimensions, metrics = [], []
        for col in numeric_cols:
            s = df[col].dropna()
            nunique = s.nunique()
            abs_max = s.abs().max() if not s.empty else 0
            if nunique <= dim_threshold_unique and abs_max <= 10_000:
                dimensions.append(col)
            else:
                metrics.append(col)
        return dimensions, metrics

    def _pick_xy(self, df: pd.DataFrame) -> Tuple[str, List[str]]:
        """
        Pick the best x-axis column and metric y-axis columns.
        Fully dataset-agnostic — no hardcoded column names or keywords.

        Priority for x-axis:
          1. Non-numeric (text/category) columns — first one wins
          2. Numeric dimension columns (low cardinality, small values)
          3. Fallback: column with fewest unique values

        y-axis: metric columns sorted by value range descending.
        Falls back to all non-x numeric if no metrics found.
        """
        numeric_cols = list(df.select_dtypes(include=["number"]).columns)
        text_cols = [c for c in df.columns if c not in numeric_cols]
        dim_cols, metric_cols = self._classify_numeric(df)

        # --- x column ---
        x_col = None
        if text_cols:
            x_col = text_cols[0]
        elif dim_cols:
            # Among dimension columns pick the one with fewest unique values
            # (e.g. quarter < month < year)
            x_col = min(dim_cols, key=lambda c: df[c].nunique())
        elif numeric_cols:
            x_col = min(numeric_cols, key=lambda c: df[c].nunique())
        else:
            x_col = df.columns[0]

        # --- y columns (metrics only) ---
        y_candidates = [c for c in metric_cols if c != x_col]

        # Fallback: any numeric that isn't x
        if not y_candidates:
            y_candidates = [c for c in numeric_cols if c != x_col]

        # Sort by value range descending so the primary metric is first
        if y_candidates:
            y_candidates.sort(key=lambda c: df[c].max() - df[c].min(), reverse=True)

        # Final fallback
        if not y_candidates:
            y_candidates = [c for c in df.columns if c != x_col][:1]

        return x_col, y_candidates

    def _format_x_axis(self, df: pd.DataFrame, x_col: str) -> pd.DataFrame:
        """
        Convert low-cardinality integer x columns to readable labels.
        Detects month (1-12) and quarter (1-4) ranges automatically.
        Works for any dataset — no column name assumptions.
        """
        df = df.copy()
        series = df[x_col]
        if not pd.api.types.is_integer_dtype(series) and not pd.api.types.is_float_dtype(series):
            return df
        try:
            vals = series.dropna().astype(int)
            if vals.min() >= 1 and vals.max() <= 12 and vals.nunique() > 1:
                # Looks like month numbers → map to names
                df[x_col] = series.map(MONTH_NAMES).fillna(series)
        except Exception:
            pass
        return df


    def auto_visualize(self, df: pd.DataFrame, chart_type: Optional[str] = None) -> go.Figure:
        """Automatically create appropriate visualization based on data."""
        if df.empty:
            return self._create_empty_chart("No data to visualize")
        
        # Auto-detect chart type if not specified
        if not chart_type:
            chart_type = self._detect_chart_type(df)
        
        visualizers = {
            'bar': self._create_bar_chart,
            'line': self._create_line_chart,
            'scatter': self._create_scatter_plot,
            'pie': self._create_pie_chart,
            'histogram': self._create_histogram,
            'box': self._create_box_plot,
            'heatmap': self._create_heatmap,
            'table': self._create_table
        }
        
        visualizer = visualizers.get(chart_type.lower(), self._create_bar_chart)
        return visualizer(df)
    
    def _detect_chart_type(self, df: pd.DataFrame) -> str:
        """
        Auto-detect chart type from data shape and statistics.
        No column-name keywords — works for any dataset.
        """
        num_cols = len(df.columns)
        num_rows = len(df)
        text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        dim_cols, metric_cols = self._classify_numeric(df)

        if num_rows == 1:
            return 'bar'

        if num_cols == 1:
            return 'histogram' if num_rows > 20 else 'bar'

        # Has a time-like dimension (low cardinality small integers, e.g. 1-12 or 1-4)
        # → line chart for trends
        has_sequential_dim = any(
            df[c].dropna().sort_values().is_monotonic_increasing
            and df[c].nunique() >= 3
            for c in dim_cols
        )
        if (dim_cols or text_cols) and metric_cols and has_sequential_dim and num_rows > 3:
            return 'line'

        # Two-column numeric scatter
        if num_cols == 2 and len(metric_cols) == 2 and num_rows > 10:
            return 'scatter'

        # Default
        return 'bar'
    
    def _create_bar_chart(self, df: pd.DataFrame) -> go.Figure:
        """Create a bar chart."""
        if len(df.columns) < 2:
            value_counts = df[df.columns[0]].value_counts()
            fig = px.bar(
                x=value_counts.index,
                y=value_counts.values,
                labels={'x': self._col_label(df.columns[0]), 'y': 'Count'},
                template=self.theme
            )
        else:
            x_col, y_cols = self._pick_xy(df)
            df = self._format_x_axis(df, x_col)
            y_col = y_cols[0] if y_cols else df.columns[-1]
            # Rename columns to clean labels for display
            rename = {c: self._col_label(c) for c in df.columns}
            df = df.rename(columns=rename)
            x_label, y_label = rename[x_col], rename[y_col]
            fig = px.bar(
                df,
                x=x_label,
                y=y_label,
                template=self.theme,
                color_discrete_sequence=['#636EFA']
            )
        fig.update_layout(
            xaxis_title=None,
            yaxis_title=None,
            bargap=0.3,
            plot_bgcolor='rgba(0,0,0,0)'
        )
        return fig
    
    def _create_line_chart(self, df: pd.DataFrame) -> go.Figure:
        """Create a line chart with smart x/y selection."""
        x_col, y_cols = self._pick_xy(df)
        df = self._format_x_axis(df, x_col)

        if not y_cols:
            return self._create_empty_chart("No numeric data for line chart")

        # Rename to clean labels before plotting
        rename = {c: self._col_label(c) for c in df.columns}
        df = df.rename(columns=rename)
        x_label = rename[x_col]
        y_label = rename[y_cols[0]]

        fig = go.Figure()
        colors = ['#00CC96', '#636EFA', '#EF553B', '#AB63FA', '#FFA15A']
        fig.add_trace(go.Scatter(
            x=df[x_label],
            y=df[y_label],
            mode='lines+markers',
            name=y_label,
            line=dict(width=2.5, color=colors[0]),
            marker=dict(size=7)
        ))

        fig.update_layout(
            template=self.theme,
            xaxis_title=x_label,
            yaxis_title=y_label,
            hovermode='x unified',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False,
        )
        # Format y-axis for large numbers
        max_val = df[y_label].max()
        if max_val > 1_000_000:
            fig.update_yaxes(tickformat='$.3s')
        elif max_val > 1_000:
            fig.update_yaxes(tickformat=',')
        return fig
    
    def _create_scatter_plot(self, df: pd.DataFrame) -> go.Figure:
        """Create a scatter plot."""
        numeric_cols = df.select_dtypes(include=['number']).columns
        
        if len(numeric_cols) < 2:
            return self._create_empty_chart("Need at least 2 numeric columns for scatter plot")
        
        fig = px.scatter(
            df,
            x=numeric_cols[0],
            y=numeric_cols[1],
            template=self.theme
        )
        
        fig.update_layout(title="Scatter Plot")
        return fig
    
    def _create_pie_chart(self, df: pd.DataFrame) -> go.Figure:
        """Create a pie chart."""
        if len(df.columns) < 2:
            value_counts = df[df.columns[0]].value_counts()
            # Limit to top 10 for readability
            if len(value_counts) > 10:
                value_counts = value_counts.head(10)
            fig = px.pie(
                values=value_counts.values,
                names=value_counts.index,
                template=self.theme,
                hole=0.3  # Donut style for better readability
            )
        else:
            # Limit to top 10 categories for readability
            df_plot = df.copy()
            if len(df_plot) > 10:
                df_plot = df_plot.nlargest(10, df.columns[1])
            
            fig = px.pie(
                df_plot,
                values=df.columns[1],
                names=df.columns[0],
                template=self.theme,
                hole=0.3  # Donut style for better readability
            )
        
        fig.update_traces(
            textposition='inside',
            textinfo='percent+label',
            hovertemplate='<b>%{label}</b><br>Value: %{value:,.0f}<br>Percentage: %{percent}<extra></extra>'
        )
        fig.update_layout(
            title="Pie Chart",
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="middle",
                y=0.5,
                xanchor="left",
                x=1.05
            )
        )
        return fig
    
    def _create_histogram(self, df: pd.DataFrame) -> go.Figure:
        """Create a histogram."""
        numeric_cols = df.select_dtypes(include=['number']).columns
        
        if len(numeric_cols) == 0:
            return self._create_empty_chart("No numeric data for histogram")
        
        fig = px.histogram(
            df,
            x=numeric_cols[0],
            template=self.theme
        )
        
        fig.update_layout(title="Histogram")
        return fig
    
    def _create_box_plot(self, df: pd.DataFrame) -> go.Figure:
        """Create a box plot."""
        numeric_cols = df.select_dtypes(include=['number']).columns
        
        if len(numeric_cols) == 0:
            return self._create_empty_chart("No numeric data for box plot")
        
        fig = go.Figure()
        
        for col in numeric_cols:
            fig.add_trace(go.Box(y=df[col], name=col))
        
        fig.update_layout(
            title="Box Plot",
            template=self.theme
        )
        return fig
    
    def _create_heatmap(self, df: pd.DataFrame) -> go.Figure:
        """Create a heatmap (correlation matrix)."""
        numeric_df = df.select_dtypes(include=['number'])
        
        if numeric_df.empty:
            return self._create_empty_chart("No numeric data for heatmap")
        
        corr_matrix = numeric_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title="Correlation Heatmap",
            template=self.theme
        )
        return fig
    
    def _create_table(self, df: pd.DataFrame) -> go.Figure:
        """Create an interactive table."""
        fig = go.Figure(data=[go.Table(
            header=dict(
                values=list(df.columns),
                fill_color='paleturquoise',
                align='left'
            ),
            cells=dict(
                values=[df[col] for col in df.columns],
                fill_color='lavender',
                align='left'
            )
        )])
        
        fig.update_layout(title="Data Table")
        return fig
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create an empty chart with a message."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20)
        )
        fig.update_layout(template=self.theme)
        return fig
    
    def create_multi_chart(self, df: pd.DataFrame, chart_configs: List[Dict[str, Any]]) -> List[go.Figure]:
        """Create multiple charts from configurations."""
        figures = []
        
        for config in chart_configs:
            chart_type = config.get('type', 'bar')
            columns = config.get('columns')
            
            if columns:
                chart_df = df[columns]
            else:
                chart_df = df
            
            fig = self.auto_visualize(chart_df, chart_type)
            
            if 'title' in config:
                fig.update_layout(title=config['title'])
            
            figures.append(fig)
        
        return figures
