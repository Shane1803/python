import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_attendance_data():
    departments = ['Engineering', 'Sales', 'Marketing', 'HR']
    dates = pd.date_range(start='2025-09-01', periods=100, freq='B') 
    df_index = pd.MultiIndex.from_product([dates, departments], names=['Date', 'Department'])
    df = pd.DataFrame(index=df_index).reset_index()

    dept_size = {
        'Engineering': 60,
        'Sales': 40,
        'Marketing': 25,
        'HR': 15
    }
    

    base_attendance_mean = {
        'Engineering': 0.92,
        'Sales': 0.88,  # Sales travels more, slightly lower attendance
        'Marketing': 0.95,
        'HR': 0.93
    }

    df['Total_Staff'] = df['Department'].map(dept_size)
    df['Base_Attendance'] = df['Department'].map(base_attendance_mean)

    daily_noise = np.random.normal(0, 0.04, len(df))
    df['Day_of_Week'] = df['Date'].dt.day_name()
    day_effect = {
        'Monday': -0.01,
        'Tuesday': 0.0,
        'Wednesday': 0.0,
        'Thursday': -0.01,
        'Friday': -0.05 
    }
    df['Day_Effect'] = df['Day_of_Week'].map(day_effect)
    
    df['Attendance_Perc'] = df['Base_Attendance'] + daily_noise + df['Day_Effect']
    
    df['Attendance_Perc'] = df['Attendance_Perc'].clip(0.70, 1.0)
    
    df['Attended_Count'] = (df['Attendance_Perc'] * df['Total_Staff']).astype(int)
    
    df['Month'] = df['Date'].dt.month_name()
    df['Absence_Count'] = df['Total_Staff'] - df['Attended_Count']
    
    return df

def create_visualizations(df):
    
    sns.set_theme(style="whitegrid")
    
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    month_order = ['September', 'October', 'November', 'December', 'January']

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=df, x='Date', y='Attendance_Perc', hue='Department', lw=2)
    plt.title('Daily Attendance Percentage Over Time by Department', fontsize=16)
    plt.ylabel('Attendance Percentage')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='Day_of_Week', y='Attendance_Perc', order=day_order, palette="Set2")
    plt.title('Attendance Distribution by Day of the Week', fontsize=16)
    plt.ylabel('Attendance Percentage')
    plt.xlabel('Day of the Week')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='Department', y='Attendance_Perc', palette="Spectral", ci=None)
    plt.title('Average Attendance Percentage by Department', fontsize=16)
    plt.ylabel('Average Attendance')
    plt.xlabel('Department')
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    plt.figure(figsize=(12, 7))
    sns.histplot(data=df, x='Attendance_Perc', hue='Department', kde=True, bins=30, multiple="stack")
    plt.title('Distribution of Daily Attendance Percentages', fontsize=16)
    plt.xlabel('Attendance Percentage')
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0%}'))
    plt.figure(figsize=(8, 6))
    numeric_df = df[['Attendance_Perc', 'Attended_Count', 'Absence_Count', 'Total_Staff']]
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='vlag', fmt='.2f', linewidths=.5)
    plt.title('Correlation Matrix of Attendance Metrics', fontsize=16)

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='Total_Staff', y='Absence_Count', hue='Department', s=100, alpha=0.7)
    plt.title('Daily Absences vs. Department Size', fontsize=16)
    plt.xlabel('Total Staff in Department')
    plt.ylabel('Number of Absences')

    plt.figure(figsize=(12, 7))
    sns.violinplot(data=df, x='Month', y='Attended_Count', hue='Department', 
                   order=month_order, palette="pastel", split=True)
    plt.title('Monthly Attendance Count Distribution by Department', fontsize=16)
    plt.xlabel('Month')
    plt.ylabel('Attended Count (Daily)')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2)
    plt.tight_layout()

    pair_data = df[['Attendance_Perc', 'Attended_Count', 'Department']]
    sns.pairplot(pair_data, hue='Department', palette='husl', corner=True)
    plt.figure(figsize=(10, 6))
    sns.pointplot(data=df, x='Month', y='Absence_Count', hue='Day_of_Week', 
                  order=month_order, hue_order=day_order, palette="tab10")
    plt.title('Average Daily Absences by Month and Day', fontsize=16)
    plt.xlabel('Month')
    plt.ylabel('Average Absences')
    plt.legend(title='Day of Week', bbox_to_anchor=(1.05, 1), loc=2)
    plt.tight_layout()

    plt.figure(figsize=(8, 8))
    dept_sizes = df.groupby('Department')['Total_Staff'].first()
    plt.pie(dept_sizes, labels=dept_sizes.index, autopct='%1.1f%%',
            startangle=140, colors=sns.color_palette('Set3'))
    plt.title('Proportion of Total Staff by Department', fontsize=16)
    
    print("Generating 10 visualizations...")
    plt.show()

if __name__ == "__main__":
    attendance_df = generate_attendance_data()
    print("Sample Data Head:")
    print(attendance_df.head())
    print("\nData Info:")
    attendance_df.info()
    
    create_visualizations(attendance_df)