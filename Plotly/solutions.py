import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

SHOW = False

FIGS = {}


def show(fig, key):
    FIGS[key] = fig
    if SHOW:
        fig.show()


df = pd.read_csv('sales.csv', parse_dates=['date'])
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.to_period('M').dt.to_timestamp()
df['quarter'] = df['date'].dt.to_period('Q').astype(str)

#1
df.info()
print(df['revenue'].describe())

m = df.groupby('month', as_index=False)['revenue'].sum()
fig1 = px.line(m, x='month', y='revenue', markers=True,
               title='Выручка по месяцам',
               labels={'month': 'Месяц', 'revenue': 'Выручка, ₽'})
show(fig1, 1)

#2
g = (df.groupby('category', as_index=False)['revenue'].sum()
       .sort_values('revenue', ascending=False))
fig2 = px.bar(g, x='category', y='revenue', text_auto='.2s',
              title='Выручка по категориям',
              labels={'category': 'Категория', 'revenue': 'Выручка, ₽'})
show(fig2, 2)

#3
top_city = (df.groupby('city', as_index=False)['revenue'].sum()
              .nlargest(5, 'revenue'))
fig3 = px.bar(top_city, x='revenue', y='city', orientation='h',
              text_auto='.2s', title='Топ-5 городов по выручке',
              labels={'revenue': 'Выручка, ₽', 'city': 'Город'})
fig3.update_yaxes(categoryorder='total ascending')
show(fig3, 3)

#4
ch = df.groupby('channel', as_index=False)['revenue'].sum()
fig4 = px.pie(ch, names='channel', values='revenue', hole=0.4,
              title='Доли каналов продаж в выручке')
fig4.update_traces(textinfo='percent+label')
show(fig4, 4)

#5
fig5 = px.histogram(df, x='customer_age', nbins=20,
                    title='Распределение возраста покупателей',
                    labels={'customer_age': 'Возраст, лет'})
fig5.update_layout(yaxis_title='Число заказов')
show(fig5, 5)
cnt, edges = np.histogram(df['customer_age'], bins=20)
i = cnt.argmax()
print(f'[5] Самый частый интервал возраста: {edges[i]:.1f}–{edges[i+1]:.1f} '
      f'({cnt[i]} заказов); медиана возраста {df.customer_age.median():.0f}')

#6
fig6 = px.scatter(df, x='unit_price', y='revenue', color='category',
                  hover_name='product', hover_data=['city'], opacity=0.7,
                  title='Цена за штуку и выручка с заказа',
                  labels={'unit_price': 'Цена за штуку, ₽',
                          'revenue': 'Выручка, ₽', 'category': 'Категория'})
show(fig6, 6)

#7
fig7 = px.box(df, x='region', y='delivery_days', points='outliers',
              title='Срок доставки по регионам',
              labels={'region': 'Регион', 'delivery_days': 'Срок доставки, дни'})
show(fig7, 7)
med = df.groupby('region')['delivery_days'].median().sort_values(ascending=False)
print(f'[7] Медианы доставки по регионам:\n{med}')

#8
gy = df.groupby(['category', 'year'], as_index=False)['revenue'].sum()
gy['year'] = gy['year'].astype(str)
fig8 = px.bar(gy, x='category', y='revenue', color='year', barmode='group',
              title='Выручка по категориям и годам',
              labels={'category': 'Категория', 'revenue': 'Выручка, ₽',
                      'year': 'Год'})
show(fig8, 8)

#9
fig9 = go.Figure(fig2)
fig9.update_layout(template='plotly_dark',
                   title=dict(text='Выручка по категориям', x=0.5),
                   font=dict(size=16), width=800, height=450,
                   legend=dict(orientation='h', y=1.1, x=0))
show(fig9, 9)

#10
fig1.write_html('chart.html', include_plotlyjs='cdn')
try:
    fig1.write_image('chart.png', scale=2)
except Exception as e:
    print('[10] PNG не сохранён:', e)

#11
mc = df.groupby(['month', 'category'], as_index=False)['revenue'].sum()
fig11 = px.line(mc, x='month', y='revenue', color='category',
                title='Выручка по месяцам и категориям',
                labels={'month': 'Месяц', 'revenue': 'Выручка, ₽',
                        'category': 'Категория'})
fig11.update_layout(hovermode='x unified')
fig11.update_yaxes(tickformat=',')
show(fig11, 11)

#12
rated = df.dropna(subset=['rating'])
fig12 = px.histogram(rated, x='rating', color='channel', barmode='overlay',
                     opacity=0.6, marginal='box', histnorm='percent',
                     title='Распределение оценок по каналам',
                     labels={'rating': 'Оценка', 'channel': 'Канал'})
fig12.update_yaxes(title_text='Доля заказов, %', row=1, col=1)
show(fig12, 12)

#13
prod = df.groupby(['product', 'category'], as_index=False).agg(
    price=('unit_price', 'mean'), qty=('quantity', 'sum'),
    revenue=('revenue', 'sum'))
fig13 = px.scatter(prod, x='price', y='qty', size='revenue', color='category',
                   hover_name='product', log_x=True, size_max=50,
                   title='Товары: цена, количество и выручка',
                   labels={'price': 'Средняя цена, ₽ (лог. шкала)',
                           'qty': 'Продано штук', 'revenue': 'Выручка, ₽',
                           'category': 'Категория'})
show(fig13, 13)

#14
fig14 = px.treemap(df, path=['region', 'city', 'category'], values='revenue',
                   color='revenue', color_continuous_scale='Blues',
                   title='Структура выручки: регион → город → категория',
                   labels={'revenue': 'Выручка, ₽'})
show(fig14, 14)

#15
fig15 = px.sunburst(df, path=['category', 'product'], values='revenue',
                    title='Выручка: категория → товар')
fig15.update_traces(textinfo='label+percent parent')
show(fig15, 15)

#16
p = df.pivot_table(index='region', columns='quarter', values='revenue',
                   aggfunc='sum')
fig16 = px.imshow(p, text_auto='.2s', aspect='auto',
                  color_continuous_scale='YlOrRd',
                  title='Выручка: регион × квартал',
                  labels=dict(x='Квартал', y='Регион', color='Выручка, ₽'))
show(fig16, 16)

#17
fig17 = px.scatter(rated, x='delivery_days', y='rating', facet_col='region',
                   facet_col_wrap=3, trendline='ols', opacity=0.5,
                   title='Срок доставки и оценка по регионам',
                   labels={'delivery_days': 'Срок доставки, дни',
                           'rating': 'Оценка', 'region': 'Регион'})
fig17.for_each_annotation(lambda a: a.update(text=a.text.split('=')[-1]))
show(fig17, 17)
r_all = rated['delivery_days'].corr(rated['rating'])
r_reg = rated.groupby('region').apply(
    lambda d: d['delivery_days'].corr(d['rating']), include_groups=False)
print(f'[17] Корреляция доставка–оценка: общая {r_all:.3f}\n{r_reg.round(3)}')

#18
order = (rated.groupby('payment_method')['rating'].mean()
              .sort_values(ascending=False).index.tolist())
fig18 = px.violin(rated, x='payment_method', y='rating', box=True,
                  points=False, category_orders={'payment_method': order},
                  title='Оценки по способам оплаты (по убыванию средней)',
                  labels={'payment_method': 'Способ оплаты', 'rating': 'Оценка'})
show(fig18, 18)

#19
q = df.groupby(['quarter', 'category'], as_index=False)['revenue'].sum()
fig19 = px.bar(q, x='category', y='revenue', animation_frame='quarter',
               range_y=[0, q['revenue'].max() * 1.05],
               title='Выручка по категориям: динамика по кварталам',
               labels={'category': 'Категория', 'revenue': 'Выручка, ₽',
                       'quarter': 'Квартал'})
show(fig19, 19)

#20
fig20 = go.Figure(fig1)
mean_rev = m['revenue'].mean()
peak = m.loc[m['revenue'].idxmax()]
fig20.add_hline(y=mean_rev, line_dash='dash', line_color='red',
                annotation_text='Среднемесячная выручка')
fig20.add_vrect(x0='2024-11-01', x1='2024-12-31', fillcolor='gray',
                opacity=0.2, line_width=0)
fig20.add_annotation(x=peak['month'], y=peak['revenue'], text='Пик продаж',
                     showarrow=True, arrowhead=2)
fig20.update_traces(line_color='royalblue', line_width=4)
fig20.update_yaxes(tickformat=',')
show(fig20, 20)
print(f'[20] Максимум: {peak["month"]:%Y-%m}, {peak["revenue"]:,.0f} ₽; '
      f'среднее по месяцам {mean_rev:,.0f} ₽')

#21
top_prod = (df.groupby('product', as_index=False)['revenue'].sum()
              .nlargest(10, 'revenue').sort_values('revenue'))
fig21 = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Выручка по месяцам', 'Топ-10 товаров по выручке',
                    'Каналы продаж', 'Возраст покупателей'),
    specs=[[{}, {}], [{'type': 'domain'}, {}]])
fig21.add_trace(go.Scatter(x=m['month'], y=m['revenue'], mode='lines+markers',
                           name='Выручка'), row=1, col=1)
fig21.add_trace(go.Bar(x=top_prod['revenue'], y=top_prod['product'],
                       orientation='h', name='Товары'), row=1, col=2)
fig21.add_trace(go.Pie(labels=ch['channel'], values=ch['revenue'], hole=0.3,
                       name='Каналы'), row=2, col=1)
fig21.add_trace(go.Histogram(x=df['customer_age'], nbinsx=20, name='Возраст'),
                row=2, col=2)
fig21.update_xaxes(title_text='Месяц', row=1, col=1)
fig21.update_yaxes(title_text='Выручка, ₽', row=1, col=1)
fig21.update_xaxes(title_text='Выручка, ₽', row=1, col=2)
fig21.update_xaxes(title_text='Возраст, лет', row=2, col=2)
fig21.update_yaxes(title_text='Число заказов', row=2, col=2)
fig21.update_layout(title_text='Дашборд продаж', showlegend=False, height=700)
show(fig21, 21)

#22
rm = df.groupby('month', as_index=False).agg(revenue=('revenue', 'sum'),
                                              rating=('rating', 'mean'))
fig22 = make_subplots(specs=[[{'secondary_y': True}]])
fig22.add_trace(go.Bar(x=rm['month'], y=rm['revenue'], name='Выручка'),
                secondary_y=False)
fig22.add_trace(go.Scatter(x=rm['month'], y=rm['rating'], name='Средняя оценка',
                           mode='lines+markers'), secondary_y=True)
fig22.update_xaxes(title_text='Месяц')
fig22.update_yaxes(title_text='Выручка, ₽', secondary_y=False)
fig22.update_yaxes(title_text='Средняя оценка', secondary_y=True)
fig22.update_layout(title_text='Выручка и средняя оценка по месяцам',
                    legend=dict(orientation='h', y=1.1, x=0))
show(fig22, 22)

#23
m25 = m[m['month'].dt.year == 2025].reset_index(drop=True).copy()
m25['delta'] = m25['revenue'].diff()
fig23 = go.Figure(go.Waterfall(
    x=m25['month'], y=m25['delta'].fillna(m25['revenue']),
    measure=['absolute'] + ['relative'] * (len(m25) - 1),
    increasing=dict(marker_color='green'),
    decreasing=dict(marker_color='red'),
    totals=dict(marker_color='steelblue')))
fig23.update_layout(title='Изменение выручки от месяца к месяцу, 2025',
                    xaxis_title='Месяц', yaxis_title='Выручка / изменение, ₽')
fig23.update_xaxes(tickformat='%b %Y')
show(fig23, 23)

#24
rev25 = df.loc[df['year'] == 2025, 'revenue'].sum()
rev24 = df.loc[df['year'] == 2024, 'revenue'].sum()
fig24 = make_subplots(rows=1, cols=4, specs=[[{'type': 'indicator'}] * 4])
fig24.add_trace(go.Indicator(
    mode='number+delta', value=rev25,
    delta=dict(reference=rev24, relative=True, valueformat='.1%'),
    number=dict(valueformat=',.0f', suffix=' ₽'),
    title=dict(text='Выручка 2025 (к 2024)')), row=1, col=1)
fig24.add_trace(go.Indicator(
    mode='number', value=df['revenue'].mean(),
    number=dict(valueformat=',.0f', suffix=' ₽'),
    title=dict(text='Средний чек')), row=1, col=2)
fig24.add_trace(go.Indicator(
    mode='number', value=df['rating'].mean(),
    number=dict(valueformat='.2f'),
    title=dict(text='Средняя оценка')), row=1, col=3)
fig24.add_trace(go.Indicator(
    mode='number', value=df['delivery_days'].mean(),
    number=dict(valueformat='.1f', suffix=' дн.'),
    title=dict(text='Средний срок доставки')), row=1, col=4)
fig24.update_layout(title_text='Ключевые показатели', height=300)
show(fig24, 24)

#25
city_tot = (df.groupby('city')['revenue'].sum()
              .sort_values(ascending=False).index.tolist())
cats = sorted(df['category'].unique())
fig25 = go.Figure()
fig25.add_trace(go.Bar(
    x=city_tot,
    y=df.groupby('city')['revenue'].sum().reindex(city_tot),
    name='Все категории'))
for c in cats:
    s = (df[df['category'] == c].groupby('city')['revenue'].sum()
           .reindex(city_tot, fill_value=0))
    fig25.add_trace(go.Bar(x=city_tot, y=s, name=c, visible=False))
n = len(cats) + 1
buttons = []
for i, label in enumerate(['Все категории'] + cats):
    vis = [j == i for j in range(n)]
    buttons.append(dict(label=label, method='update',
                        args=[{'visible': vis},
                              {'title': f'Выручка по городам: {label}'}]))
fig25.update_layout(
    title='Выручка по городам: Все категории',
    xaxis_title='Город', yaxis_title='Выручка, ₽', showlegend=False,
    updatemenus=[dict(type='dropdown', x=1.0, xanchor='right', y=1.15,
                      buttons=buttons)])
fig25.update_yaxes(tickformat=',')
show(fig25, 25)

#26
wk = df.set_index('date')['revenue'].resample('W').sum().reset_index()
fig26 = px.line(wk, x='date', y='revenue', title='Выручка по неделям',
                labels={'date': 'Неделя', 'revenue': 'Выручка, ₽'})
fig26.update_xaxes(rangeslider_visible=True, rangeselector=dict(buttons=[
    dict(count=1, label='1м', step='month', stepmode='backward'),
    dict(count=3, label='3м', step='month', stepmode='backward'),
    dict(count=6, label='6м', step='month', stepmode='backward'),
    dict(step='all', label='Всё')]))
fig26.update_yaxes(tickformat=',')
show(fig26, 26)

#27
dims = ['unit_price', 'quantity', 'revenue', 'delivery_days', 'rating']
fig27 = px.scatter_matrix(df, dimensions=dims, color='category', opacity=0.6,
                          title='Матрица рассеяния числовых признаков',
                          labels={'unit_price': 'Цена', 'quantity': 'Кол-во',
                                  'revenue': 'Выручка',
                                  'delivery_days': 'Доставка',
                                  'rating': 'Оценка', 'category': 'Категория'})
fig27.update_traces(diagonal_visible=False)
fig27.update_layout(height=800)
show(fig27, 27)
corr = df[dims].corr()
pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
             .sort_values(key=abs, ascending=False))
print(f'[27] Самые сильные корреляции:\n{pairs.head(4).round(3)}')

#28
pr = (df.groupby('product', as_index=False)['revenue'].sum()
        .sort_values('revenue', ascending=False).reset_index(drop=True))
pr['cum_pct'] = pr['revenue'].cumsum() / pr['revenue'].sum() * 100
n80 = int((pr['cum_pct'] < 80).sum() + 1)
fig28 = make_subplots(specs=[[{'secondary_y': True}]])
fig28.add_trace(go.Bar(x=pr['product'], y=pr['revenue'], name='Выручка'),
                secondary_y=False)
fig28.add_trace(go.Scatter(x=pr['product'], y=pr['cum_pct'], mode='lines+markers',
                           name='Накопленная доля, %'), secondary_y=True)
fig28.add_hline(y=80, line_dash='dash', line_color='red',
                annotation_text='80 %', secondary_y=True)
fig28.update_xaxes(title_text='Товар', tickangle=-45)
fig28.update_yaxes(title_text='Выручка, ₽', secondary_y=False)
fig28.update_yaxes(title_text='Накопленная доля, %', range=[0, 105],
                   secondary_y=True)
fig28.update_layout(title_text='Диаграмма Парето по товарам',
                    legend=dict(orientation='h', y=1.1, x=0))
show(fig28, 28)
print(f'[28] 80 % выручки дают {n80} товаров из {len(pr)}: '
      f'{", ".join(pr["product"][:n80])}')

#29
fig29 = px.parallel_categories(
    df, dimensions=['region', 'channel', 'category', 'payment_method'],
    color='revenue', color_continuous_scale='Viridis',
    title='Путь заказа: регион → канал → категория → оплата',
    labels={'region': 'Регион', 'channel': 'Канал', 'category': 'Категория',
            'payment_method': 'Оплата', 'revenue': 'Выручка, ₽'})
show(fig29, 29)
paths = (df.groupby(['region', 'channel', 'category', 'payment_method'])
           .size().sort_values(ascending=False))
print(f'[29] Самые массовые пути (число заказов):\n{paths.head(3)}')

#30
pio.templates['mine'] = go.layout.Template(layout=dict(
    font=dict(family='Arial', size=14),
    colorway=['#264653', '#2a9d8f', '#e9c46a', '#f4a261', '#e76f51'],
    plot_bgcolor='white'))
pio.templates.default = 'mine'

best_month = m.loc[m['revenue'].idxmax()]
top_cat = g.iloc[0]
growth = rev25 / rev24 - 1
top_city_name = top_city.iloc[0]
share_top_ch = ch.sort_values('revenue', ascending=False).iloc[0]
share_top_ch_pct = share_top_ch['revenue'] / ch['revenue'].sum() * 100

figA = px.line(m, x='month', y='revenue', markers=True,
               labels={'month': 'Месяц', 'revenue': 'Выручка, ₽'})
figA.update_yaxes(tickformat=',')
figB = go.Figure(fig28)
figC = make_subplots(rows=1, cols=2, specs=[[{'type': 'domain'}, {}]],
                     subplot_titles=('Доли каналов', 'Возраст покупателей'))
figC.add_trace(go.Pie(labels=ch['channel'], values=ch['revenue'], hole=0.4),
               row=1, col=1)
figC.add_trace(go.Histogram(x=df['customer_age'], nbinsx=20), row=1, col=2)
figC.update_xaxes(title_text='Возраст, лет', row=1, col=2)
figC.update_yaxes(title_text='Число заказов', row=1, col=2)
figC.update_layout(showlegend=False)
figD = go.Figure(fig25)
figE = go.Figure(fig16)
figE.update_layout(title=None)
figF = go.Figure(fig14)
figF.update_layout(title=None)

sections = [
    ('1. Динамика выручки по месяцам', figA,
     f'Лучший месяц — {best_month["month"]:%m.%Y} '
     f'({best_month["revenue"]:,.0f} ₽). Выручка 2025 года '
     f'{"выше" if growth > 0 else "ниже"} 2024 на {abs(growth):.1%}.'),
    ('2. Парето по товарам', figB,
     f'{n80} из {len(pr)} товаров дают 80 % выручки; лидер — '
     f'{pr["product"][0]}. Ассортимент сильно сконцентрирован.'),
    ('3. Каналы и аудитория', figC,
     f'Главный канал — «{share_top_ch["channel"]}» '
     f'({share_top_ch_pct:.0f} % выручки). Основная масса покупателей '
     f'— 30–35 лет.'),
    ('4. Выручка по городам (интерактивно)', figD,
     f'Больше всего приносит {top_city_name["city"]} '
     f'({top_city_name["revenue"]:,.0f} ₽). '
     f'Меню справа позволяет посмотреть вклад каждой категории.'),
    ('5. Регион × квартал', figE,
     'Тепловая карта показывает, в каких регионах и кварталах выручка '
     'максимальна, а где есть провалы.'),
    ('6. Структура выручки', figF,
     f'Лидирующая категория — «{top_cat["category"]}» '
     f'({top_cat["revenue"] / df["revenue"].sum():.0%} выручки). '
     f'Клик по сектору раскрывает регион → город → категория.'),
]

parts = []
for k, (title, f, text) in enumerate(sections):
    f.update_layout(template='mine', height=480, margin=dict(t=40))
    html = f.to_html(full_html=False,
                     include_plotlyjs='cdn' if k == 0 else False)
    parts.append(f'<section><h2>{title}</h2>{html}'
                 f'<p class="note">{text}</p></section>')

page = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Аналитика продаж</title>
<style>
 body {{sans-serif; max-width: 1000px; margin: 0 auto;
        padding: 24px; color: #222;}}
 h1 {{color: #264653;}} h2 {{color: #2a9d8f; margin-top: 40px;}}
 .note {{background: #f4f1de; padding: 10px 14px; border-left: 4px solid #e9c46a;}}
</style></head><body>
<h1>Аналитика интернет-магазина, 2024–2025</h1>
{''.join(parts)}
</body></html>"""
with open('analytics.html', 'w', encoding='utf-8') as fh:
    fh.write(page)
print('[30] analytics.html собран')
