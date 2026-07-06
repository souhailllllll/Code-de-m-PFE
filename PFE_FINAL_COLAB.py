# ╔══════════════════════════════════════════════════════════════╗
# ║  PFE — Modélisation comportementale des DAV                  ║
# ║  Impact sur la gestion du risque de liquidité                ║
# ║  Application à Bank Al Yousr                                 ║
# ║  VERSION GOOGLE COLAB — CODE COMPLET                         ║
# ╚══════════════════════════════════════════════════════════════╝

# ── ÉTAPE 0 : Installation (décommenter si nécessaire) ────────
# !pip install xgboost statsmodels scikit-learn openpyxl -q

# ── ÉTAPE 1 : Imports ─────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.stats import gaussian_kde, pearsonr
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import os

%matplotlib inline

# ── ÉTAPE 2 : Configuration ───────────────────────────────────
PALETTE = {
    'primary':'#1B4F72','secondary':'#2E86AB','accent':'#A23B72',
    'gold':'#F18F01','teal':'#2CA58D','light':'#E8F4FD',
    'dark':'#1C2833','gray':'#7F8C8D','danger':'#C0392B','success':'#27AE60',
}
MODEL_COLORS = {'Holt-Winters':'#2E86AB','XGBoost':'#F18F01','Réel':'#1C2833'}

plt.rcParams.update({
    'figure.facecolor':'white','axes.facecolor':'#FAFCFF',
    'axes.grid':True,'grid.color':'#D5E8F3','grid.linewidth':0.6,
    'grid.linestyle':'--','axes.spines.top':False,'axes.spines.right':False,
    'axes.titlecolor':PALETTE['primary'],'axes.titleweight':'bold',
    'axes.titlesize':13,'axes.labelsize':11,'font.family':'DejaVu Sans',
    'legend.framealpha':0.9,'figure.dpi':120,
})
fmt_mdh = mticker.FuncFormatter(lambda x,_: f'{x:,.2f}')
fmt_pct = mticker.FuncFormatter(lambda x,_: f'{x:.1f}%')
MOIS_FR = ['Jan','Fév','Mar','Avr','Mai','Jun','Jul','Aoû','Sep','Oct','Nov','Déc']

def show(fig, title=''):
    if title:
        print(f'\n📊 {title}')
    plt.tight_layout()
    plt.show()

def compute_metrics(y_true, y_pred, nom):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true-y_pred)/y_true))*100
    r2   = r2_score(y_true, y_pred)
    q = ('🟢 Excellente' if mape<5 else '🟡 Bonne' if mape<10
         else '🟠 Acceptable' if mape<20 else '🔴 Insuffisante')
    print(f'\n  ┌─ {nom}')
    print(f'  │  MAE  : {mae:.2f} MDH')
    print(f'  │  RMSE : {rmse:.2f} MDH')
    print(f'  │  MAPE : {mape:.2f}%  → {q}')
    print(f'  └─ R²   : {r2:.4f}')
    return {'Modèle':nom,'MAE':round(mae,2),'RMSE':round(rmse,2),
            'MAPE (%)':round(mape,2),'R²':round(r2,4),'Qualité':q}

print('✅ Configuration prête')

# ════════════════════════════════════════════════════════════════
# CONSTRUCTION DE LA BASE DE DONNÉES
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  CONSTRUCTION DE LA BASE MENSUELLE')
print('='*60)

COEFFICIENTS_SAISONNIERS = {
    1:0.91,2:0.93,3:0.89,4:0.92,5:0.97,6:1.02,
    7:1.14,8:1.16,9:1.05,10:1.03,11:0.99,12:1.09
}

data_sem = pd.DataFrame({
    'Date':['2021-12-31','2022-06-30','2022-12-31','2023-06-30',
            '2023-12-31','2024-06-30','2024-12-31','2025-06-30','2025-12-31'],
    'DAV':[561.47,710.11,871.94,1040.10,1334.97,1553.52,1897.03,1977.03,2210.29],
    'Tx_directeur_BAM':[1.5,1.5,2.5,3.0,3.0,2.75,2.5,2.25,2.25],
    'PIB':[1290.51,1313.77,1337.03,1412.62,1487.03,1546.99,1604.64,1660.68,1718.40],
    'Tx_Inflation':[1.4,6.6,6.6,6.1,6.1,2.3,2.3,0.8,0.8],
    'M3':[1437.02,1484.82,1527.47,1620.38,1708.35,1806.73,1898.98,1947.85,1989.72],
})
data_sem['Date'] = pd.to_datetime(data_sem['Date'])
data_sem = data_sem.set_index('Date').sort_index()

g = 0.10
extra = pd.DataFrame({
    'Date':['2020-06-30','2020-12-31','2021-06-30'],
    'DAV':[561.47/(1+g)**3,561.47/(1+g)**2,561.47/(1+g)**1],
    'Tx_directeur_BAM':[2.25,1.50,1.50],
    'PIB':[1290.51/(1.02)**3,1290.51/(1.02)**2,1290.51/(1.02)**1],
    'Tx_Inflation':[0.7,0.9,1.2],
    'M3':[1437.02/(1.025)**3,1437.02/(1.025)**2,1437.02/(1.025)**1],
})
extra['Date'] = pd.to_datetime(extra['Date'])
extra = extra.set_index('Date')

start = pd.DataFrame({
    'DAV':[561.47/(1+g)**3.5],'Tx_directeur_BAM':[2.25],
    'PIB':[1290.51/(1.02)**3.5],'Tx_Inflation':[0.7],
    'M3':[1437.02/(1.025)**3.5],
}, index=[pd.Timestamp('2020-01-31')])

all_sem = pd.concat([start,extra,data_sem]).sort_index()
monthly_dates = pd.date_range('2020-01-31','2025-12-31',freq='ME')
df_interp = (all_sem.reindex(all_sem.index.union(monthly_dates))
             .interpolate(method='time').reindex(monthly_dates))
df_interp['DAV_MDH'] = (df_interp['DAV'] *
    df_interp.index.month.map(COEFFICIENTS_SAISONNIERS)).round(2)
df_interp = df_interp.drop(columns=['DAV'])
df_interp['Mois']      = df_interp.index.month
df_interp['Trimestre'] = df_interp.index.quarter
df_interp['Semestre']  = (df_interp.index.month>6).astype(int)+1
df_interp['Annee']     = df_interp.index.year
for col in ['PIB','Tx_Inflation','Tx_directeur_BAM','M3']:
    df_interp[col] = df_interp[col].round(2)

df = df_interp.copy()
dav_series = df['DAV_MDH'].asfreq('ME')
VAR_CIBLE = 'DAV_MDH'
MACRO = ['PIB','Tx_Inflation','Tx_directeur_BAM','M3']
VARS_ALL = [VAR_CIBLE]+MACRO

print(f'✅ Base construite : {len(df)} observations')
print(f'   {df.index[0].strftime("%B %Y")} → {df.index[-1].strftime("%B %Y")}')
print(f'   DAV min : {df[VAR_CIBLE].min():,.2f} MDH')
print(f'   DAV max : {df[VAR_CIBLE].max():,.2f} MDH')

print('\nAperçu de la base mensuelle :')
display(df[VARS_ALL].round(2))

# ════════════════════════════════════════════════════════════════
# FIGURE 00 — Construction des données
# ════════════════════════════════════════════════════════════════
dav_linear = df[VAR_CIBLE] / df.index.month.map(COEFFICIENTS_SAISONNIERS)
sem_dates = ['2021-12-31','2022-06-30','2022-12-31','2023-06-30',
             '2023-12-31','2024-06-30','2024-12-31','2025-06-30','2025-12-31']
sem_vals  = [561.47,710.11,871.94,1040.10,1334.97,1553.52,1897.03,1977.03,2210.29]

fig,axes = plt.subplots(2,1,figsize=(15,10),gridspec_kw={'hspace':0.4})
axes[0].plot(df.index,dav_linear,color=PALETTE['gray'],linewidth=2.2,
             marker='o',markersize=3.5,label='Interpolation linéaire pure')
axes[0].fill_between(df.index,dav_linear,alpha=0.12,color=PALETTE['gray'])
axes[0].set_title('AVANT — Interpolation linéaire pure',fontweight='bold',color=PALETTE['gray'])
axes[0].set_ylabel('DAV (MDH)'); axes[0].yaxis.set_major_formatter(fmt_mdh)
axes[0].legend(fontsize=9)

axes[1].fill_between(df.index,df[VAR_CIBLE],alpha=0.13,color=PALETTE['secondary'])
axes[1].plot(df.index,df[VAR_CIBLE],color=PALETTE['primary'],linewidth=2.2,
             marker='o',markersize=3.5,markerfacecolor=PALETTE['gold'],
             markeredgecolor='white',markeredgewidth=0.7,
             label='DAV_MDH (interpolation + coefficients saisonniers)')
axes[1].scatter([pd.Timestamp(d) for d in sem_dates],sem_vals,
                color=PALETTE['danger'],s=90,zorder=8,edgecolors='white',
                linewidths=1.2,label='Points semestriels réels')
z = np.polyfit(range(len(df)),df[VAR_CIBLE],1)
axes[1].plot(df.index,np.poly1d(z)(range(len(df))),'--',
             color=PALETTE['danger'],linewidth=1.6,alpha=0.7,
             label=f'Tendance (+{z[0]:.1f} MDH/mois)')
axes[1].set_title('APRÈS — Interpolation linéaire + coefficients saisonniers',
                  fontweight='bold',color=PALETTE['primary'])
axes[1].set_ylabel('DAV (MDH)'); axes[1].yaxis.set_major_formatter(fmt_mdh)
axes[1].legend(fontsize=9,ncol=2)
fig.suptitle('Figure 0 — Construction des données mensuelles\nBank Al Yousr 2020–2025',
             fontsize=13,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 0 — Construction des données')

# ════════════════════════════════════════════════════════════════
# FIGURE 01 — Statistiques descriptives
# ════════════════════════════════════════════════════════════════
stats_df = df[VARS_ALL].describe().T.copy()
stats_df['Médiane']   = df[VARS_ALL].median()
stats_df['Asymétrie'] = df[VARS_ALL].skew()
stats_df['CV (%)']    = df[VARS_ALL].std()/df[VARS_ALL].mean()*100
disp = stats_df[['count','mean','std','CV (%)','min','25%','50%','75%','max']].round(2)
disp.columns = ['N','Moyenne','Écart-type','CV (%)','Min','Q1','Q2','Q3','Max']

fig,ax = plt.subplots(figsize=(16,3.5)); ax.axis('off')
tbl = ax.table(cellText=disp.values,rowLabels=disp.index,
               colLabels=disp.columns,loc='center',cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.1,2.2)
for (r,c),cell in tbl.get_celld().items():
    cell.set_edgecolor('#C8DCF0')
    if r==0: cell.set_facecolor(PALETTE['primary']); cell.set_text_props(color='white',fontweight='bold')
    elif c==-1: cell.set_facecolor(PALETTE['secondary']); cell.set_text_props(color='white',fontweight='bold')
    elif r%2==0: cell.set_facecolor(PALETTE['light'])
ax.set_title('Figure 1 — Statistiques descriptives · Base mensuelle 2020–2025',
             fontsize=12,fontweight='bold',color=PALETTE['primary'],pad=18)
show(fig,'Figure 1 — Statistiques descriptives')

# ════════════════════════════════════════════════════════════════
# FIGURE 02 — Série temporelle
# ════════════════════════════════════════════════════════════════
fig,ax = plt.subplots(figsize=(15,6))
ax.fill_between(df.index,df[VAR_CIBLE],alpha=0.13,color=PALETTE['secondary'])
ax.plot(df.index,df[VAR_CIBLE],color=PALETTE['primary'],linewidth=2.2,
        marker='o',markersize=3.5,markerfacecolor=PALETTE['gold'],
        markeredgecolor='white',markeredgewidth=0.7,label='DAV_MDH (mensuel)')
z = np.polyfit(range(len(df)),df[VAR_CIBLE],1)
ax.plot(df.index,np.poly1d(z)(range(len(df))),'--',color=PALETTE['danger'],
        linewidth=1.8,alpha=0.75,label=f'Tendance (+{z[0]:.1f} MDH/mois)')
ax.plot(df.index,df[VAR_CIBLE].rolling(6,center=True).mean(),
        '-.',color=PALETTE['teal'],linewidth=1.8,alpha=0.8,label='Moyenne mobile 6 mois')
ax.scatter([pd.Timestamp(d) for d in sem_dates],sem_vals,
           color=PALETTE['danger'],s=70,zorder=8,edgecolors='white',
           linewidths=1,label='Points semestriels réels')
ax.set_ylabel('DAV (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
ax.set_title('Figure 2 — Évolution des Dépôts à Vue · Janvier 2020 – Décembre 2025',
             fontweight='bold',color=PALETTE['primary'])
ax.legend(fontsize=9,ncol=2)
show(fig,'Figure 2 — Série temporelle')

# ════════════════════════════════════════════════════════════════
# FIGURE 03 — Histogrammes
# ════════════════════════════════════════════════════════════════
clrs = [PALETTE['primary'],PALETTE['secondary'],PALETTE['accent'],
        PALETTE['teal'],PALETTE['gold']]
fig,axes = plt.subplots(2,3,figsize=(17,10))
for i,var in enumerate(VARS_ALL):
    ax = axes.flatten()[i]; data = df[var].dropna()
    n,bins,_ = ax.hist(data,bins=14,color=clrs[i],edgecolor='white',alpha=0.82)
    kde = gaussian_kde(data); xr = np.linspace(data.min(),data.max(),300)
    ax.plot(xr,kde(xr)*len(data)*(bins[1]-bins[0]),color=PALETTE['dark'],linewidth=2.2)
    ax.axvline(data.median(),color=PALETTE['danger'],linestyle='--',linewidth=1.8,
               label=f'Méd:{data.median():.1f}')
    ax.axvline(data.mean(),color=PALETTE['gold'],linestyle='-.',linewidth=1.8,
               label=f'Moy:{data.mean():.1f}')
    ax.set_title(var,fontweight='bold',color=PALETTE['primary']); ax.legend(fontsize=7.5)
axes.flatten()[-1].set_visible(False)
fig.suptitle('Figure 3 — Distribution des variables',
             fontsize=13,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 3 — Histogrammes')

# ════════════════════════════════════════════════════════════════
# FIGURE 04 — Boxplot saisonnier
# ════════════════════════════════════════════════════════════════
data_by_month = [df[df.index.month==m][VAR_CIBLE].values for m in range(1,13)]
fig,axes = plt.subplots(2,1,figsize=(15,10),gridspec_kw={'height_ratios':[3,1],'hspace':0.35})
bp = axes[0].boxplot(data_by_month,labels=MOIS_FR,patch_artist=True,
    medianprops=dict(color=PALETTE['danger'],linewidth=2.8))
for i,patch in enumerate(bp['boxes']):
    patch.set_facecolor(plt.cm.Blues(0.25+0.55*i/11)); patch.set_alpha(0.85)
axes[0].set_ylabel('DAV (MDH)'); axes[0].yaxis.set_major_formatter(fmt_mdh)
axes[0].set_title('Figure 4 — Distribution mensuelle des DAV · Saisonnalité',
                  fontweight='bold',color=PALETTE['primary'])
medians = [np.median(d) for d in data_by_month]
axes[1].plot(range(1,13),medians,color=PALETTE['primary'],linewidth=2.2,
             marker='o',markersize=7,markerfacecolor=PALETTE['gold'],
             markeredgecolor='white',markeredgewidth=1)
axes[1].fill_between(range(1,13),medians,alpha=0.12,color=PALETTE['primary'])
axes[1].set_xticks(range(1,13)); axes[1].set_xticklabels(MOIS_FR,fontsize=9)
axes[1].set_ylabel('Médiane (MDH)'); axes[1].yaxis.set_major_formatter(fmt_mdh)
axes[1].set_title('Profil saisonnier · Médianes mensuelles',
                  fontsize=10,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 4 — Boxplot saisonnier')

# ════════════════════════════════════════════════════════════════
# FIGURE 05 — Scatter corrélations
# ════════════════════════════════════════════════════════════════
sc_clrs = [PALETTE['secondary'],PALETTE['accent'],PALETTE['teal'],PALETTE['gold']]
fig,axes = plt.subplots(2,2,figsize=(15,11))
for i,var in enumerate(MACRO):
    ax = axes.flatten()[i]; x = df[var].dropna(); y = df[VAR_CIBLE][x.index]
    ax.scatter(x,y,color=sc_clrs[i],alpha=0.75,s=60,edgecolors='white',linewidths=0.7,zorder=5)
    z2 = np.polyfit(x,y,1); xl = np.linspace(x.min(),x.max(),200)
    ax.plot(xl,np.poly1d(z2)(xl),color=PALETTE['danger'],linewidth=2.2,linestyle='--')
    r,pval = pearsonr(x,y)
    ax.text(0.05,0.95,f'r = {r:.3f}\np {"< 0.001" if pval<0.001 else f"= {pval:.3f}"}',
            transform=ax.transAxes,fontsize=11,fontweight='bold',color=PALETTE['danger'],va='top',
            bbox=dict(boxstyle='round,pad=0.4',facecolor='white',edgecolor=PALETTE['light'],alpha=0.92))
    ax.set_xlabel(var); ax.set_ylabel('DAV_MDH')
    ax.set_title(f'DAV_MDH vs {var}',fontweight='bold',color=PALETTE['primary'])
    ax.yaxis.set_major_formatter(fmt_mdh)
fig.suptitle('Figure 5 — Corrélations DAV_MDH vs variables macroéconomiques',
             fontsize=13,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 5 — Scatter corrélations')

# ════════════════════════════════════════════════════════════════
# FIGURE 06 — Heatmap corrélation
# ════════════════════════════════════════════════════════════════
corr = df[VARS_ALL].corr()
cmap_div = LinearSegmentedColormap.from_list('div',[PALETTE['danger'],'white',PALETTE['primary']],N=256)
fig,axes = plt.subplots(1,2,figsize=(15,6))
sns.heatmap(corr,ax=axes[0],cmap=cmap_div,center=0,vmin=-1,vmax=1,
            annot=True,fmt='.2f',annot_kws={'size':11,'weight':'bold'},
            linewidths=1.8,linecolor='white',square=True)
axes[0].set_title('Figure 6a — Matrice de corrélation de Pearson',
                  fontweight='bold',color=PALETTE['primary'])
corr_dav = corr[VAR_CIBLE].drop(VAR_CIBLE).sort_values()
bar_clrs = [PALETTE['danger'] if v<0 else PALETTE['primary'] for v in corr_dav.values]
bars = axes[1].barh(corr_dav.index,corr_dav.values,color=bar_clrs,alpha=0.85,height=0.55)
for bar,val in zip(bars,corr_dav.values):
    axes[1].text(val+(0.03 if val>=0 else -0.03),bar.get_y()+bar.get_height()/2,
                 f'{val:.3f}',va='center',ha='left' if val>=0 else 'right',
                 fontsize=10,fontweight='bold')
axes[1].set_xlim(-1.1,1.1)
axes[1].set_title('Figure 6b — Corrélations avec DAV_MDH',
                  fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 6 — Heatmap corrélation')

# ════════════════════════════════════════════════════════════════
# FIGURE 07 — Décomposition saisonnière
# ════════════════════════════════════════════════════════════════
decomp = seasonal_decompose(dav_series,model='additive',period=12,extrapolate_trend='freq')
fig = plt.figure(figsize=(15,13)); gs = fig.add_gridspec(4,1,hspace=0.45)
comps = [(dav_series,'Série originale',PALETTE['primary'],False),
         (decomp.trend,'Tendance',PALETTE['secondary'],False),
         (decomp.seasonal,'Saisonnalité',PALETTE['teal'],False),
         (decomp.resid,'Résidus',PALETTE['accent'],True)]
for idx,(serie,label,col,is_resid) in enumerate(comps):
    ax = fig.add_subplot(gs[idx])
    if is_resid:
        ax.bar(serie.index,serie,color=col,alpha=0.65,width=20)
        ax.axhline(0,color=PALETTE['dark'],linewidth=1.2)
    else:
        ax.fill_between(serie.index,serie,alpha=0.12,color=col)
        ax.plot(serie.index,serie,color=col,linewidth=2.2)
    ax.set_ylabel(label,fontsize=10,fontweight='bold',color=col)
    ax.yaxis.set_major_formatter(fmt_mdh)
fig.get_axes()[0].set_title('Figure 7 — Décomposition saisonnière additive · DAV_MDH',
                             fontsize=13,fontweight='bold',color=PALETTE['primary'],pad=15)
show(fig,'Figure 7 — Décomposition saisonnière')

# ════════════════════════════════════════════════════════════════
# FIGURE 08 — Test ADF
# ════════════════════════════════════════════════════════════════
def run_adf(serie,nom,regression='ct'):
    res = adfuller(serie.dropna(),autolag='AIC',regression=regression)
    return {'Série':nom,'Stat. ADF':round(res[0],4),'p-value':round(res[1],4),
            'Lags':res[2],'VC 1%':round(res[4]['1%'],3),'VC 5%':round(res[4]['5%'],3),
            'Stationnaire':'✅ Oui' if res[1]<0.05 else '❌ Non'}

adf_res = pd.DataFrame([run_adf(dav_series,'Niveau','ct'),
                        run_adf(dav_series.diff(),'1ère diff.','c'),
                        run_adf(dav_series.diff().diff(),'2ème diff.','c')])
print('\nRésultats Test ADF :')
display(adf_res)

fig,ax = plt.subplots(figsize=(14,3)); ax.axis('off')
tbl = ax.table(cellText=adf_res.values,colLabels=adf_res.columns,loc='center',cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1.2,2.5)
for (r,c),cell in tbl.get_celld().items():
    cell.set_edgecolor('#C8DCF0')
    if r==0: cell.set_facecolor(PALETTE['primary']); cell.set_text_props(color='white',fontweight='bold')
    elif r%2==0: cell.set_facecolor(PALETTE['light'])
ax.set_title('Figure 8 — Tests ADF · Stationnarité de DAV_MDH',
             fontsize=12,fontweight='bold',color=PALETTE['primary'],pad=18)
show(fig,'Figure 8 — Tableau ADF')

# ════════════════════════════════════════════════════════════════
# FIGURE 09 — ACF / PACF
# ════════════════════════════════════════════════════════════════
dav_niv = dav_series.dropna()
dav_d1  = dav_series.diff().dropna()
fig,axes = plt.subplots(2,2,figsize=(15,9),gridspec_kw={'hspace':0.45,'wspace':0.35})
for col_i,(serie,titre,col) in enumerate([
    (dav_niv,'Niveau',PALETTE['primary']),
    (dav_d1,'1ère différence',PALETTE['teal'])
]):
    nl = min(24,serie.dropna().shape[0]//2-1)
    plot_acf(serie,ax=axes[0,col_i],lags=24,alpha=0.05,color=col,
             vlines_kwargs={'colors':col,'linewidth':1.8},zero=False,title='')
    axes[0,col_i].set_title(f'ACF · {titre}',fontsize=11,fontweight='bold',color=PALETTE['primary'])
    plot_pacf(serie,ax=axes[1,col_i],lags=nl,method='ywm',alpha=0.05,color=col,
              vlines_kwargs={'colors':col,'linewidth':1.8},zero=False,title='')
    axes[1,col_i].set_title(f'PACF · {titre}',fontsize=11,fontweight='bold',color=PALETTE['primary'])
fig.suptitle('Figure 9 — Corrélogrammes ACF et PACF · DAV_MDH',
             fontsize=13,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 9 — ACF/PACF')

# ════════════════════════════════════════════════════════════════
# PHASE 2 — PRÉPARATION DES DONNÉES
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  PHASE 2 — PRÉPARATION DES DONNÉES')
print('='*60)

df2 = df.copy()
LAGS = [1,2,3,12]
for lag in LAGS:
    df2[f'lag{lag}'] = df2[VAR_CIBLE].shift(lag)
df2 = df2.dropna()

FEATURES = MACRO+[f'lag{l}' for l in LAGS]+['Mois','Trimestre','Semestre','Annee']
N_TEST=12; N_TRAIN=len(df2)-N_TEST; CUTOFF=df2.index[N_TRAIN]
df_train=df2.iloc[:N_TRAIN]; df_test=df2.iloc[N_TRAIN:]
X_train=df_train[FEATURES]; y_train=df_train[VAR_CIBLE]
X_test=df_test[FEATURES];   y_test=df_test[VAR_CIBLE]
hw_train=dav_series.iloc[:-N_TEST]; hw_test=dav_series.iloc[-N_TEST:]
train_s=df2[VAR_CIBLE].iloc[:N_TRAIN]; test_s=df2[VAR_CIBLE].iloc[N_TRAIN:]

print(f'\n  Train: {df_train.index[0].strftime("%b %Y")} → {df_train.index[-1].strftime("%b %Y")} ({N_TRAIN} obs.)')
print(f'  Test : {CUTOFF.strftime("%b %Y")} → {df_test.index[-1].strftime("%b %Y")} ({N_TEST} obs.)')

# FIGURE 10 — Split train/test
fig,ax = plt.subplots(figsize=(15,5))
ax.fill_between(hw_train.index,hw_train,alpha=0.12,color=PALETTE['primary'])
ax.fill_between(hw_test.index,hw_test,alpha=0.18,color=PALETTE['success'])
ax.plot(hw_train.index,hw_train,color=PALETTE['primary'],linewidth=2,
        marker='o',markersize=3.5,markerfacecolor=PALETTE['gold'],
        markeredgecolor='white',label=f'Entraînement ({N_TRAIN} obs.)')
ax.plot(hw_test.index,hw_test,color=PALETTE['success'],linewidth=2.5,
        marker='o',markersize=5.5,label=f'Test ({N_TEST} obs.)')
ax.axvline(CUTOFF,color=PALETTE['danger'],linewidth=2,linestyle='--',
           label=f'Coupure : {CUTOFF.strftime("%B %Y")}')
ax.set_ylabel('DAV (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
ax.set_title(f'Figure 10 — Split chronologique · 80% Train / 20% Test\nCoupure : {CUTOFF.strftime("%B %Y")}',
             fontweight='bold',color=PALETTE['primary'])
ax.legend(fontsize=10)
show(fig,'Figure 10 — Split train/test')

# ════════════════════════════════════════════════════════════════
# PHASE 3 — MODÉLISATION
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  PHASE 3 — MODÉLISATION')
print('='*60)
resultats = []

# ── Holt-Winters ─────────────────────────────────────────────
print('\n  → Holt-Winters en cours...')
best_aic,best_hw,best_hw_p = np.inf,None,None
for tr in ['add','mul']:
    for se in ['add','mul']:
        try:
            m = ExponentialSmoothing(hw_train,trend=tr,seasonal=se,
                seasonal_periods=12,initialization_method='estimated').fit(optimized=True)
            if m.aic<best_aic: best_aic=m.aic; best_hw=m; best_hw_p=(tr,se)
        except: pass

hw_pred = best_hw.forecast(N_TEST); hw_pred.index = hw_test.index
met_hw  = compute_metrics(hw_test.values,hw_pred.values,'Holt-Winters')
resultats.append(met_hw)
res_hw  = hw_test.values - hw_pred.values
std_hw  = np.std(res_hw)
alpha_hw=best_hw.params['smoothing_level']
beta_hw =best_hw.params['smoothing_trend']
gamma_hw=best_hw.params['smoothing_seasonal']

print(f'\n  Config: trend={best_hw_p[0]}, seasonal={best_hw_p[1]} | AIC={best_aic:.1f}')
print(f'  α={alpha_hw:.4f} | β={beta_hw:.4f} | γ={gamma_hw:.4f}')

# FIGURE 11 — Holt-Winters
fig,axes = plt.subplots(2,1,figsize=(15,10),gridspec_kw={'height_ratios':[3,1],'hspace':0.35})
ax1=axes[0]
ax1.fill_between(hw_train.index,hw_train,alpha=0.10,color=PALETTE['primary'])
ax1.plot(hw_train.index,hw_train,color=PALETTE['primary'],linewidth=1.8,alpha=0.65,label='Entraînement')
ax1.plot(hw_train.index,best_hw.fittedvalues,color=PALETTE['secondary'],linewidth=1.2,
         linestyle=':',alpha=0.8,label='Valeurs ajustées')
ax1.plot(hw_test.index,hw_test,color=MODEL_COLORS['Réel'],linewidth=2.8,
         marker='o',markersize=7,markerfacecolor='white',
         markeredgecolor=MODEL_COLORS['Réel'],markeredgewidth=2,
         label='Réelles (test)',zorder=8)
ax1.plot(hw_pred.index,hw_pred,color=MODEL_COLORS['Holt-Winters'],linewidth=2.5,
         marker='s',markersize=7,markerfacecolor=MODEL_COLORS['Holt-Winters'],
         markeredgecolor='white',markeredgewidth=1,linestyle='--',
         label='Prévisions HW',zorder=7)
ax1.fill_between(hw_pred.index,hw_pred-1.96*std_hw,hw_pred+1.96*std_hw,
                 alpha=0.18,color=MODEL_COLORS['Holt-Winters'],label='IC 95%')
ax1.axvline(CUTOFF,color=PALETTE['danger'],linewidth=1.8,linestyle=':')
ax1.text(0.02,0.97,f"MAE:{met_hw['MAE']:.2f} | RMSE:{met_hw['RMSE']:.2f} | MAPE:{met_hw['MAPE (%)']:.2f}% | R²:{met_hw['R²']:.4f}",
         transform=ax1.transAxes,fontsize=10,va='top',fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.5',facecolor='white',
                   edgecolor=MODEL_COLORS['Holt-Winters'],linewidth=1.5,alpha=0.95))
ax1.set_ylabel('DAV (MDH)'); ax1.yaxis.set_major_formatter(fmt_mdh)
ax1.set_title(f'Figure 11 — Holt-Winters · trend={best_hw_p[0]}, seasonal={best_hw_p[1]}\n'
              f'AIC={best_aic:.1f} · α={alpha_hw:.3f} · β={beta_hw:.3f} · γ={gamma_hw:.3f}',
              fontweight='bold',color=PALETTE['primary'])
ax1.legend(fontsize=9,ncol=2)
axes[1].bar(hw_test.index,res_hw,
            color=[PALETTE['success'] if r>=0 else PALETTE['danger'] for r in res_hw],
            alpha=0.75,width=20)
axes[1].axhline(0,color=PALETTE['dark'],linewidth=1.2)
axes[1].set_ylabel('Résidu (MDH)'); axes[1].yaxis.set_major_formatter(fmt_mdh)
axes[1].set_title('Résidus · Holt-Winters',fontsize=10,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 11 — Holt-Winters')

# ── XGBoost ──────────────────────────────────────────────────
print('\n  → XGBoost en cours (peut prendre 1-2 minutes)...')
tscv = TimeSeriesSplit(n_splits=5)
xgb_grid = {'n_estimators':[100,200],'max_depth':[3,5],
             'learning_rate':[0.05,0.1],'subsample':[0.8,1.0],
             'colsample_bytree':[0.8,1.0]}
xgb_gs = GridSearchCV(XGBRegressor(random_state=42,verbosity=0),
                       xgb_grid,cv=tscv,scoring='neg_mean_squared_error',n_jobs=-1)
xgb_gs.fit(X_train,y_train)
xgb_best = xgb_gs.best_estimator_
xgb_pred = xgb_best.predict(X_test)
met_xgb  = compute_metrics(y_test.values,xgb_pred,'XGBoost')
resultats.append(met_xgb)
res_xgb  = test_s.values - xgb_pred
fi_xgb   = pd.Series(xgb_best.feature_importances_,index=FEATURES).sort_values()
print(f'\n  Hyperparamètres retenus : {xgb_gs.best_params_}')

# FIGURE 12 — XGBoost
fig,axes = plt.subplots(1,2,figsize=(16,5))
ax1=axes[0]
ax1.plot(train_s.index,train_s,color=PALETTE['primary'],linewidth=1.5,alpha=0.6,label='Entraînement')
ax1.plot(test_s.index,test_s,color=MODEL_COLORS['Réel'],linewidth=2.8,
         marker='o',markersize=7,markerfacecolor='white',
         markeredgecolor=MODEL_COLORS['Réel'],markeredgewidth=2,
         label='Réelles (test)',zorder=8)
ax1.plot(test_s.index,xgb_pred,color=MODEL_COLORS['XGBoost'],linewidth=2.5,
         marker='*',markersize=8,linestyle='--',label='Prévisions XGBoost',zorder=7)
ax1.axvline(CUTOFF,color=PALETTE['danger'],linewidth=1.5,linestyle=':')
ax1.text(0.02,0.97,f"MAE:{met_xgb['MAE']:.2f} | MAPE:{met_xgb['MAPE (%)']:.2f}% | R²:{met_xgb['R²']:.4f}",
         transform=ax1.transAxes,fontsize=10,va='top',fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.5',facecolor='white',
                   edgecolor=MODEL_COLORS['XGBoost'],linewidth=1.5,alpha=0.95))
ax1.set_title('Figure 12a — XGBoost · Prévisions vs Réelles',fontweight='bold',color=PALETTE['primary'])
ax1.set_ylabel('DAV (MDH)'); ax1.yaxis.set_major_formatter(fmt_mdh); ax1.legend(fontsize=9)
bars = axes[1].barh(fi_xgb.index,fi_xgb.values,
                    color=[PALETTE['gold'] if v>0.08 else PALETTE['accent'] for v in fi_xgb.values],
                    alpha=0.85)
for bar,val in zip(bars,fi_xgb.values):
    axes[1].text(bar.get_width()+0.003,bar.get_y()+bar.get_height()/2,
                 f'{val:.3f}',va='center',fontsize=8.5)
axes[1].set_title('Figure 12b — Importance des variables',fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 12 — XGBoost')

# ════════════════════════════════════════════════════════════════
# PHASE 4 — ÉVALUATION COMPARATIVE
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  PHASE 4 — ÉVALUATION COMPARATIVE')
print('='*60)
eval_df = pd.DataFrame(resultats).sort_values('MAPE (%)')
print('\nPerformances comparées :')
display(eval_df[['Modèle','MAE','RMSE','MAPE (%)','R²','Qualité']])

# FIGURE 13 — Tableau comparatif
fig,ax = plt.subplots(figsize=(12,3)); ax.axis('off')
cell_text = [[r['Modèle'],f"{r['MAE']:.2f}",f"{r['RMSE']:.2f}",
              f"{r['MAPE (%)']:.2f}%",f"{r['R²']:.4f}",r['Qualité']]
             for _,r in eval_df.iterrows()]
tbl = ax.table(cellText=cell_text,
               colLabels=['Modèle','MAE (MDH)','RMSE (MDH)','MAPE (%)','R²','Qualité'],
               loc='center',cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.3,2.5)
for (r,c),cell in tbl.get_celld().items():
    cell.set_edgecolor('#C8DCF0')
    if r==0: cell.set_facecolor(PALETTE['primary']); cell.set_text_props(color='white',fontweight='bold')
    elif r==1: cell.set_facecolor('#D5F5E3')
    else: cell.set_facecolor('#FEF9E7')
ax.set_title('Figure 13 — Comparaison des performances · Holt-Winters vs XGBoost',
             fontsize=12,fontweight='bold',color=PALETTE['primary'],pad=20)
show(fig,'Figure 13 — Tableau comparatif')

# FIGURE 14 — Comparaison graphique
fig,ax = plt.subplots(figsize=(15,6))
ax.fill_between(hw_train.index,hw_train,alpha=0.07,color=PALETTE['primary'])
ax.plot(hw_train.index,hw_train,color=PALETTE['primary'],linewidth=1.5,alpha=0.5,label='Entraînement')
ax.plot(hw_test.index,hw_test,color=MODEL_COLORS['Réel'],linewidth=3,marker='o',markersize=6,
        label='Valeurs réelles',zorder=10)
ax.plot(hw_test.index,hw_pred,color=MODEL_COLORS['Holt-Winters'],linewidth=2.5,
        marker='s',markersize=6,linestyle='--',
        label=f"Holt-Winters (MAPE={met_hw['MAPE (%)']:.2f}%)")
ax.plot(test_s.index,xgb_pred,color=MODEL_COLORS['XGBoost'],linewidth=2.5,
        marker='*',markersize=8,linestyle='--',
        label=f"XGBoost (MAPE={met_xgb['MAPE (%)']:.2f}%)")
ax.axvline(CUTOFF,color=PALETTE['danger'],linewidth=1.8,linestyle=':',
           label=f'Coupure {CUTOFF.strftime("%b %Y")}')
ax.set_ylabel('DAV (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
ax.set_title('Figure 14 — Comparaison · Holt-Winters vs XGBoost',
             fontweight='bold',color=PALETTE['primary'])
ax.legend(fontsize=9,ncol=2)
show(fig,'Figure 14 — Comparaison modèles')

# FIGURE 15 — Résidus côte à côte
fig,axes = plt.subplots(1,2,figsize=(15,5))
for ax,(mname,pred,res) in zip(axes,[
    ('Holt-Winters',hw_pred.values,res_hw),
    ('XGBoost',xgb_pred,res_xgb)
]):
    ax.bar(hw_test.index,res,
           color=[PALETTE['success'] if r>=0 else PALETTE['danger'] for r in res],
           alpha=0.75,width=20)
    ax.axhline(0,color=PALETTE['dark'],linewidth=1.2)
    ax.axhline(res.mean(),color=MODEL_COLORS[mname],linewidth=1.8,linestyle='--',
               label=f'Biais: {res.mean():.1f}')
    ax.set_title(f'Résidus · {mname}',fontweight='bold',color=PALETTE['primary'])
    ax.set_ylabel('Erreur (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
    ax.legend(fontsize=9)
fig.suptitle('Figure 15 — Analyse des résidus · Période de test 2025',
             fontsize=13,fontweight='bold',color=PALETTE['primary'])
show(fig,'Figure 15 — Résidus')

# FIGURE 16 — Métriques bar chart
fig,axes = plt.subplots(1,2,figsize=(14,6))
model_list = eval_df['Modèle'].tolist()
x = np.arange(len(model_list)); w = 0.38
b1 = axes[0].bar(x-w/2,eval_df['MAE'],w,label='MAE',color=PALETTE['secondary'],alpha=0.85)
b2 = axes[0].bar(x+w/2,eval_df['RMSE'],w,label='RMSE',color=PALETTE['accent'],alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(model_list)
axes[0].set_ylabel('Erreur (MDH)'); axes[0].legend()
axes[0].set_title('Figure 16a — MAE et RMSE',fontweight='bold',color=PALETTE['primary'])
for b in list(b1)+list(b2):
    axes[0].text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{b.get_height():.1f}',ha='center',fontsize=10)
mclrs = [MODEL_COLORS[m] for m in model_list]
bars3 = axes[1].bar(model_list,eval_df['MAPE (%)'],color=mclrs,alpha=0.85)
ax2r = axes[1].twinx()
ax2r.plot(model_list,eval_df['R²'],'ko-',linewidth=2.2,markersize=8,label='R²',zorder=10)
axes[1].set_ylabel('MAPE (%)'); ax2r.set_ylabel('R²')
axes[1].set_title('Figure 16b — MAPE et R²',fontweight='bold',color=PALETTE['primary'])
for bar in bars3:
    axes[1].text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.1,
                 f'{bar.get_height():.2f}%',ha='center',fontsize=10)
ax2r.legend(loc='upper right')
show(fig,'Figure 16 — Métriques')

# ════════════════════════════════════════════════════════════════
# PRÉVISIONS 2026
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  PRÉVISIONS HORS-ÉCHANTILLON 2026')
print('='*60)

future_dates = pd.date_range('2026-01-31',periods=12,freq='ME')

# HW 2026
hw_full = ExponentialSmoothing(dav_series,trend=best_hw_p[0],seasonal=best_hw_p[1],
    seasonal_periods=12,initialization_method='estimated').fit(optimized=True)
hw_2026 = hw_full.forecast(12); hw_2026.index = future_dates

# XGBoost 2026 récursif
xgb_full = XGBRegressor(**xgb_gs.best_params_,random_state=42,verbosity=0)
xgb_full.fit(df2[FEATURES],df2[VAR_CIBLE])
xgb_2026_list = []; last = df2.iloc[-1].copy()
for mo in range(1,13):
    d = future_dates[mo-1]; r = last.copy()
    r['Mois']=d.month; r['Annee']=d.year
    r['Trimestre']=(d.month-1)//3+1; r['Semestre']=1 if d.month<=6 else 2
    for mac in MACRO:
        sl = (df2[mac].iloc[-1]-df2[mac].iloc[-6])/6; r[mac]=df2[mac].iloc[-1]+sl*mo
    r['lag1']=xgb_2026_list[-1] if len(xgb_2026_list)>=1 else df2[VAR_CIBLE].iloc[-1]
    r['lag2']=xgb_2026_list[-2] if len(xgb_2026_list)>=2 else df2[VAR_CIBLE].iloc[-2]
    r['lag3']=xgb_2026_list[-3] if len(xgb_2026_list)>=3 else df2[VAR_CIBLE].iloc[-3]
    r['lag12']=(df2[VAR_CIBLE].iloc[-12+mo-1] if mo<=12 else xgb_2026_list[mo-13])
    xgb_2026_list.append(xgb_full.predict(pd.DataFrame([r[FEATURES]]))[0])
xgb_2026 = pd.Series(xgb_2026_list,index=future_dates)

# Tableau prévisions
mois_long = ['Janvier','Février','Mars','Avril','Mai','Juin',
             'Juillet','Août','Septembre','Octobre','Novembre','Décembre']
fc2026 = pd.DataFrame({
    'Mois':mois_long,
    'Holt-Winters':hw_2026.values.round(2),
    'XGBoost':xgb_2026.values.round(2),
})
print('\nPrévisions mensuelles 2026 (en MDH) :')
display(fc2026)

# FIGURE 17 — Prévisions 2026
fig,ax = plt.subplots(figsize=(16,7))
ax.fill_between(dav_series.index,dav_series,alpha=0.07,color=PALETTE['primary'])
ax.plot(dav_series.index,dav_series,color=PALETTE['dark'],linewidth=2,label='Historique 2020–2025')
ax.axvline(pd.Timestamp('2026-01-01'),color=PALETTE['danger'],linewidth=2,linestyle=':',label='Début 2026')
ax.plot(future_dates,hw_2026.values,color=MODEL_COLORS['Holt-Winters'],linewidth=2.5,
        marker='s',markersize=7,linestyle='--',label='Holt-Winters 2026')
ax.fill_between(future_dates,hw_2026-1.96*std_hw,hw_2026+1.96*std_hw,
                alpha=0.18,color=MODEL_COLORS['Holt-Winters'],label='IC 95% HW')
ax.plot(future_dates,xgb_2026.values,color=MODEL_COLORS['XGBoost'],linewidth=2.5,
        marker='*',markersize=9,linestyle='--',label='XGBoost 2026')
ax.set_ylabel('DAV (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
ax.set_title('Figure 17 — Prévisions DAV 2026 · Holt-Winters et XGBoost',
             fontweight='bold',color=PALETTE['primary'])
ax.legend(fontsize=9,ncol=2)
show(fig,'Figure 17 — Prévisions 2026')

# FIGURE 18 — Tableau prévisions
fig,ax = plt.subplots(figsize=(12,5.5)); ax.axis('off')
tbl2 = ax.table(cellText=fc2026.values,colLabels=fc2026.columns,loc='center',cellLoc='center')
tbl2.auto_set_font_size(False); tbl2.set_fontsize(10); tbl2.scale(1.2,2)
for (r,c),cell in tbl2.get_celld().items():
    cell.set_edgecolor('#C8DCF0')
    if r==0: cell.set_facecolor(PALETTE['primary']); cell.set_text_props(color='white',fontweight='bold')
    elif r%2==0: cell.set_facecolor(PALETTE['light'])
ax.set_title('Figure 18 — Prévisions mensuelles DAV 2026 (en MDH)',
             fontsize=12,fontweight='bold',color=PALETTE['primary'],pad=20)
show(fig,'Figure 18 — Tableau prévisions 2026')

# ════════════════════════════════════════════════════════════════
# CONVENTION D'ÉCOULEMENT
# ════════════════════════════════════════════════════════════════
print('\n' + '='*60)
print('  CONVENTION D\'ÉCOULEMENT (méthode Benati)')
print('='*60)

mu_dav    = df[VAR_CIBLE].mean()
sigma_dav = df[VAR_CIBLE].std(ddof=1)
cv_dav    = sigma_dav / mu_dav

encours_ref = xgb_2026.iloc[0]
part_vol    = encours_ref * cv_dav
part_stab   = encours_ref * (1-cv_dav)
duree_vol   = 3; duree_stab = 120
sv = part_vol/duree_vol; ss = part_stab/duree_stab

print(f'\nPhase 1 — Calibration : μ={mu_dav:,.2f} | σ={sigma_dav:,.2f} | σ/μ={cv_dav*100:.2f}%')
print(f'Phase 2 — Segmentation (Jan 2026 XGBoost = {encours_ref:,.2f} MDH) :')
print(f'  Part volatile ({cv_dav*100:.2f}%) = {part_vol:,.2f} MDH')
print(f'  Part stable   ({(1-cv_dav)*100:.2f}%) = {part_stab:,.2f} MDH')
print(f'Phase 4 — Cinétique : Volatile → {sv:,.2f} MDH/mois × 3 | Stable → {ss:.2f} MDH/mois × 120')

tranches = [('Mois 1',sv,ss),('Mois 2',sv,ss),('Mois 3',sv,ss),
            ('Mois 4–6',0,ss*3),('Mois 7–12',0,ss*6),
            ('An 1–5',0,ss*48),('An 5–10',0,ss*60)]
rows=[]; cumul=0
for lab,v,s in tranches:
    tot=v+s; cumul+=tot
    rows.append({'Période':lab,'Volatile (MDH)':round(v,2),'Stable (MDH)':round(s,2),
                 'Total sorti (MDH)':round(tot,2),'Restant (MDH)':round(max(encours_ref-cumul,0),2)})
ecoul_df = pd.DataFrame(rows)
print('\nTableau d\'écoulement :')
display(ecoul_df)

# FIGURE — Calibration + segmentation
fig,axes = plt.subplots(2,1,figsize=(15,11),gridspec_kw={'height_ratios':[3,1],'hspace':0.38})
ax1=axes[0]
ax1.fill_between(df.index,0,df[VAR_CIBLE]*(1-cv_dav),alpha=0.65,color=PALETTE['success'],
                 label=f'Part stable ({(1-cv_dav)*100:.2f}%)')
ax1.fill_between(df.index,df[VAR_CIBLE]*(1-cv_dav),df[VAR_CIBLE],alpha=0.55,color=PALETTE['danger'],
                 label=f'Part volatile ({cv_dav*100:.2f}%)')
ax1.plot(df.index,df[VAR_CIBLE],color=PALETTE['primary'],linewidth=2.2,
         marker='o',markersize=3.5,markerfacecolor=PALETTE['gold'],
         markeredgecolor='white',markeredgewidth=0.7,label='DAV totaux',zorder=5)
ax1.text(0.02,0.97,f"μ={mu_dav:,.2f} MDH | σ={sigma_dav:,.2f} MDH | σ/μ={cv_dav*100:.2f}%\n"
         f"Part volatile (Jan 2026)={part_vol:,.2f} MDH | Stable={part_stab:,.2f} MDH",
         transform=ax1.transAxes,fontsize=9.5,va='top',fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.4',facecolor='white',edgecolor=PALETTE['primary'],linewidth=1.2,alpha=0.95))
ax1.set_ylabel('DAV (MDH)'); ax1.yaxis.set_major_formatter(fmt_mdh)
ax1.set_title(f'Phases 1&2 — Calibration et segmentation · σ/μ={cv_dav*100:.2f}%',
              fontweight='bold',color=PALETTE['primary'])
ax1.legend(fontsize=9,ncol=2)
taux_gl = (pd.Series(df[VAR_CIBLE].values).expanding().std() /
           pd.Series(df[VAR_CIBLE].values).expanding().mean()*100).fillna(0)
ax2=axes[1]
ax2.plot(df.index,taux_gl.values,color=PALETTE['danger'],linewidth=2,label='Taux de volatilité cumulé σ/μ')
ax2.axhline(cv_dav*100,color=PALETTE['primary'],linewidth=1.8,linestyle='--',
            label=f'Taux final : {cv_dav*100:.2f}%')
ax2.fill_between(df.index,taux_gl.values,alpha=0.15,color=PALETTE['danger'])
ax2.set_ylabel('σ/μ (%)'); ax2.set_ylim(0,100); ax2.legend(fontsize=9)
show(fig,'Phase 1&2 — Calibration et segmentation')

# FIGURE — Phase 3 : prévisions XGBoost 2026
prev_xgb = xgb_2026.values
prev_vol  = [v*cv_dav for v in prev_xgb]
prev_stab = [v*(1-cv_dav) for v in prev_xgb]
x = np.arange(len(MOIS_FR))
fig,ax = plt.subplots(figsize=(15,6))
ax.bar(x,prev_stab,color=PALETTE['success'],alpha=0.80,label=f'Part stable ({(1-cv_dav)*100:.2f}%)')
ax.bar(x,prev_vol,bottom=prev_stab,color=PALETTE['danger'],alpha=0.80,label=f'Part volatile ({cv_dav*100:.2f}%)')
ax.plot(x,prev_xgb,color=PALETTE['primary'],linewidth=2.5,marker='o',markersize=7,
        markerfacecolor=PALETTE['gold'],markeredgecolor='white',markeredgewidth=1,
        label='Encours total (XGBoost)',zorder=5)
ax.set_xticks(x); ax.set_xticklabels(MOIS_FR,fontsize=10)
ax.set_ylabel('DAV prévu (MDH)'); ax.yaxis.set_major_formatter(fmt_mdh)
ax.set_title('Phase 3 — Prévisions XGBoost 2026 · Décomposition stable / volatile',
             fontweight='bold',color=PALETTE['primary'])
ax.legend(fontsize=9,ncol=3)
show(fig,'Phase 3 — Prévisions XGBoost 2026')

# FIGURE — Phase 4 : cinétique d'amortissement
mois_h = np.arange(0,121)
vol_r  = np.clip(part_vol  - sv*mois_h,0,None)
stab_r = np.clip(part_stab - ss*mois_h,0,None)
tot_r  = vol_r + stab_r

fig,axes = plt.subplots(2,1,figsize=(15,11),gridspec_kw={'height_ratios':[3,2],'hspace':0.40})
ax1=axes[0]
ax1.fill_between(mois_h,0,stab_r,alpha=0.65,color=PALETTE['success'],label='Part stable restante')
ax1.fill_between(mois_h,stab_r,tot_r,alpha=0.55,color=PALETTE['danger'],label='Part volatile restante')
ax1.plot(mois_h,tot_r,color=PALETTE['primary'],linewidth=2.5,label='Encours total restant')
ax1.axvline(3,color=PALETTE['danger'],linewidth=1.5,linestyle=':',alpha=0.8)
ax1.annotate(f'Encours initial\n{encours_ref:,.0f} MDH (Jan 2026)',
             xy=(0,encours_ref),xytext=(8,encours_ref*0.95),
             arrowprops=dict(arrowstyle='->',color=PALETTE['dark'],lw=1.5),fontsize=9)
ax1.annotate(f'Fin volatile · Mois 3\n{stab_r[3]:,.0f} MDH restants',
             xy=(3,stab_r[3]),xytext=(15,stab_r[3]+120),
             arrowprops=dict(arrowstyle='->',color=PALETTE['danger'],lw=1.5),
             fontsize=9,color=PALETTE['danger'],fontweight='bold')
ax1.set_ylabel('Encours restant (MDH)'); ax1.yaxis.set_major_formatter(fmt_mdh)
ax1.set_xlim(0,120); ax1.set_xticks(range(0,121,12))
ax1.set_xticklabels([f'An {i//12}' for i in range(0,121,12)])
ax1.set_title(f'Phase 4 — Cinétique d\'amortissement · Encours initial : {encours_ref:,.0f} MDH\n'
              f'Volatile → 3 mois · Stable → 10 ans',
              fontweight='bold',color=PALETTE['primary'])
ax1.legend(fontsize=9)

s_vol  = np.where(mois_h[1:]<=duree_vol,  sv, 0)
s_stab = np.where(mois_h[1:]<=duree_stab, ss, 0)
ax2=axes[1]
ax2.bar(mois_h[1:],s_vol,color=PALETTE['danger'],alpha=0.80,
        label=f'Volatile ({sv:,.0f} MDH/mois × 3)',width=0.8)
ax2.bar(mois_h[1:],s_stab,bottom=s_vol,color=PALETTE['success'],alpha=0.80,
        label=f'Stable ({ss:.2f} MDH/mois × 120)',width=0.8)
ax2.axvline(3,color=PALETTE['danger'],linewidth=1.5,linestyle=':',alpha=0.8)
ax2.annotate(f'Pic de sortie\n{sv+ss:,.0f} MDH/mois\n(mois 1–3)',
             xy=(2,sv+ss),xytext=(15,(sv+ss)*0.85),
             arrowprops=dict(arrowstyle='->',color=PALETTE['danger'],lw=1.5),
             fontsize=9,color=PALETTE['danger'],fontweight='bold')
ax2.set_ylabel('Sortie mensuelle (MDH)'); ax2.yaxis.set_major_formatter(fmt_mdh)
ax2.set_xlim(0,120); ax2.set_xticks(range(0,121,12))
ax2.set_xticklabels([f'An {i//12}' for i in range(0,121,12)])
ax2.set_title('Sorties mensuelles · Pic (mois 1–3) puis décroissance',
              fontsize=11,fontweight='bold',color=PALETTE['primary'])
ax2.legend(fontsize=9)
show(fig,'Phase 4 — Cinétique d\'amortissement')

print('\n' + '='*60)
print('  ✅ ANALYSE COMPLÈTE TERMINÉE')
print(f'  Taux de volatilité σ/μ = {cv_dav*100:.2f}%')
print(f'  Part volatile = {part_vol:,.2f} MDH → sort en 3 mois ({sv:,.2f} MDH/mois)')
print(f'  Part stable   = {part_stab:,.2f} MDH → sort en 10 ans ({ss:.2f} MDH/mois)')
print(f'  XGBoost MAPE = {met_xgb["MAPE (%)"]:.2f}% | HW MAPE = {met_hw["MAPE (%)"]:.2f}%')
print('='*60)
