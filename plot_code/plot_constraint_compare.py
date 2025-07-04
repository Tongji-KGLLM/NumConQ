import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
palette = {
    'Numerical Constraints': '#B0B0B0',  # Light Gray
    'Mixed Constraints': '#808080',      # Medium Gray
    'Non-Numerical Constraints': '#404040' # Dark Gray
}
# New data
labels = ['height', 'weight', 'age', 'games', 'gender', 'country', 'sport', 'event', 'medal']
values = [0.1359, 0.1132, 0.2400, 0.5492, 0.9353, 0.7492, 0.9059, 0.6393, 0.4522]

# Capitalize the first letter of each label
labels = [label.capitalize() for label in labels]

# Define color mapping
# - Height, Weight, Age: Sky Blue (Numerical Constraints)
# - Games: Light Green (Mixed Constraints)
# - Gender, Country, Sport, Event, Medal: Orange (Non-Numerical Constraints)
color_map = {
    'Height': '#B0B0B0',
    'Weight': '#B0B0B0',
    'Age': '#B0B0B0',
    'Games': '#808080',
    'Gender': '#404040',
    'Country': '#404040',
    'Sport': '#404040',
    'Event': '#404040',
    'Medal': '#404040'
}

# Assign colors based on labels
colors = [color_map[label] for label in labels]

# X-axis positions
x = np.arange(len(labels))
bar_width = 0.6  # Adjust bar width as needed

fig, ax = plt.subplots(figsize=(10, 6))

# Plot the bar chart (set edgecolor to 'none' to remove border)
bars = ax.bar(x, values, bar_width, color=colors, edgecolor='none')

# Set x-axis labels and ticks
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20 if len(labels) > 3 else 0)

# Set axis labels and title
dim_name = "Constraint"  # Updated from "Feature" to "Constraint"
base_name = "mydata"      # You can change this as needed
ax.set_xlabel(dim_name.capitalize())  # X-axis label
ax.set_ylabel("Consistency Scores (%)")          # Y-axis label

# Format y-axis to display percentages
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylim(0, 1)  # Ensure y-axis goes up to 100%

# Add legend with updated English titles
legend_elements = [
    Patch(facecolor='#B0B0B0', edgecolor='black', label='Numerical Constraints'),
    Patch(facecolor='#808080', edgecolor='black', label='Mixed Constraints'),
    Patch(facecolor='#404040', edgecolor='black', label='Non-Numerical Constraints')
]
#ax.legend(handles=legend_elements)
plt.legend(handles=legend_elements, bbox_to_anchor=(0.5, 1.15), loc="upper center", ncol=3, frameon=False)

# Remove the annotations that display percentages on top of the bars

plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()

# Save the chart as a PDF file
pdf_filename = f"constraint_compare.pdf"
plt.savefig(pdf_filename, format='pdf', dpi=300, bbox_inches="tight")
print(f"Dimension '{dim_name}' chart has been saved as PDF: {pdf_filename}")

plt.close(fig)  # Close the figure to prevent overlap with subsequent plots
