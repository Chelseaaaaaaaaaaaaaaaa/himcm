"""Presentation-only sensitivity figures from the revised model result tables."""
from __future__ import annotations

from pathlib import Path
from shutil import copy2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

if __package__:
    from .figure_style import apply_style, COLORS, panel_label, finish_figure, style_axes, save_figure
else:
    from figure_style import apply_style, COLORS, panel_label, finish_figure, style_axes, save_figure

VENUES = [('abu_dhabi_amphitheatre', 'Abu Dhabi amphitheatre'), ('miami_station', 'Miami station')]


def station_sensitivity(out, figures):
    table = pd.read_csv(Path(out) / 'q2b_sensitivity.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 4.25), sharex=True)
    fig.subplots_adjust(left=.17, right=.96, bottom=.19, top=.76, wspace=.40)
    for letter, ax, parameter, title in zip('ab', axes,
            ('outdoor_exchange', 'interzone_mixing'), ('Outdoor exchange halved', 'Interzone mixing halved')):
        selected = table.loc[table.perturbed_parameter.eq(parameter)].set_index('device')
        for y, name in enumerate('ABC'):
            value = float(selected.loc[name, 'delta_G_total_pct'])
            ax.hlines(y, min(0, value), max(0, value), color=COLORS[name], lw=2.3, alpha=.50)
            ax.scatter(value, y, s=52, color=COLORS[name], edgecolors='white', linewidths=.6, zorder=3)
            ax.annotate(f'{value:+.2f}%' if abs(value)>.005 else '0.00%', (value,y), xytext=(7,0),
                        textcoords='offset points', va='center', fontsize=8.8, color=COLORS[name], fontweight='semibold')
        ax.axvline(0, color=COLORS['muted'], lw=.8)
        ax.set_yticks(range(3), ['A  Fan', 'B  Evaporative', 'C  Large evaporative'])
        if letter == 'b':
            ax.set_yticklabels(list('ABC'))
        ax.set_ylim(2.5, -.5)
        ax.set_xlim(-1.5, 14.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=7)
        style_axes(ax, 'x')
        panel_label(ax,letter,title)
    finish_figure(fig,'Sensitivity to station air exchange',
                  'One assumption at a time · fixed equipment deployment and operating pulse')
    fig.supxlabel('Change in total useful cooling relative to the dynamic baseline',y=.075,fontsize=9.5)
    fig.text(.17,.018,'Off has zero baseline service; its percentage change is undefined.',fontsize=8,color=COLORS['muted'])
    save_figure(fig,Path(figures)/'q2b_sensitivity.png')
    plt.close(fig)


def cost_sensitivity(out, figures):
    table=pd.read_csv(Path(out)/'q4_cost_sensitivity.csv')
    fig,axes=plt.subplots(1,2,figsize=(9.3,4.6),sharex=True)
    fig.subplots_adjust(left=.15,right=.97,bottom=.20,top=.73,wspace=.38)
    parameters=[('capital','Capital cost'),('electricity_price','Electricity tariff'),
                ('water_price','Water price'),('budget','Budget')]
    largest=0
    for _,group in table.groupby('venue_id'):
        baseline=float(group.loc[group.scenario_id.eq('base'),'season_cost_usd'].iloc[0])
        largest=max(largest,float(abs(group.season_cost_usd/baseline*100-100).max()))
    limit=max(10,largest*1.32)
    for letter,ax,(venue,title) in zip('ab',axes,VENUES):
        group=table.loc[table.venue_id.eq(venue)].set_index('scenario_id')
        baseline=float(group.loc['base','season_cost_usd'])
        for y,(key,_) in enumerate(parameters):
            low,high=[100*(float(group.loc[f'{key}_{factor}x','season_cost_usd'])/baseline-1)
                      for factor in ('0.75','1.25')]
            ax.hlines(y,min(low,high),max(low,high),color='#C1CDD4',lw=2,zorder=1)
            ax.scatter(low,y,s=41,marker='D',facecolors='white',edgecolors=COLORS['B'],linewidths=1.25,zorder=3)
            ax.scatter(high,y,s=43,facecolors=COLORS['C'],edgecolors='white',linewidths=.6,zorder=2)
            if abs(low-high)<.01:
                ax.annotate('0.0%',(low,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8,color=COLORS['muted'])
            else:
                for value,direction in [(low,-1),(high,1)]:
                    ax.annotate(f'{value:+.1f}%',(value,y),xytext=(0,-direction*9),textcoords='offset points',
                                ha='center',va='bottom' if direction<0 else 'top',fontsize=8.2,color=COLORS['ink'])
        ax.axvline(0,color=COLORS['muted'],lw=.8)
        ax.set_xlim(-limit,limit)
        ax.set_ylim(3.55,-.62)
        ax.set_yticks(range(4),[p[1] for p in parameters])
        ax.tick_params(axis='y',length=0,pad=7)
        ax.spines['left'].set_visible(False)
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        style_axes(ax,'x')
        panel_label(ax,letter,title)
        ax.text(0,-.19,f'Baseline first-season cost: ${baseline:,.0f}',transform=ax.transAxes,
                fontsize=8.3,color=COLORS['muted'])
    handles=[Line2D([],[],marker='D',mfc='white',mec=COLORS['B'],color='none',label='Assumption −25%'),
             Line2D([],[],marker='o',mfc=COLORS['C'],color='none',label='Assumption +25%')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.145,.857),ncol=2)
    finish_figure(fig,'Sensitivity of first-season cost','Re-evaluate the feasible catalogue under each economic assumption')
    fig.supxlabel('Change in selected-policy cost relative to the baseline',y=.061,fontsize=9.5)
    fig.text(.15,.012,'All displayed economic cases retain P011; zero effects are preserved.',fontsize=8,color=COLORS['muted'])
    save_figure(fig,Path(figures)/'q4_cost_sensitivity.png')
    plt.close(fig)


def preference_sensitivity(out,figures):
    table=pd.read_csv(Path(out)/'q4_preference_sensitivity.csv')
    profiles=[('balanced','Balanced'),('comfort_priority','Comfort priority'),
              ('electricity_priority','Energy priority'),('cost_priority','Cost priority')]
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.75),sharex=True)
    fig.subplots_adjust(left=.20,right=.97,bottom=.19,top=.73,wspace=.65)
    for letter,ax,(venue,title) in zip('ab',axes,VENUES):
        group=table.loc[table.venue_id.eq(venue)].set_index('preference_profile')
        reference=group.loc['balanced']
        ids=[]
        for y,(key,label) in enumerate(profiles):
            row=group.loc[key]
            ids.append(f"{label}\n{row.winner_policy_id}")
            for dy,column,color in [(-.16,'service_person_c_h',COLORS['B']),(.16,'energy_kwh',COLORS['A'])]:
                value=float(row[column]/reference[column]*100)
                ax.barh(y+dy,value,height=.26,color=color,zorder=2)
                ax.text(value+2,y+dy,f'{value:.0f}%',va='center',fontsize=8,color=color)
        ax.axvline(100,color='#A7B7C1',lw=.8,ls='--',zorder=1)
        ax.set_yticks(range(4),ids)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.set_ylim(3.55,-.55)
        ax.set_xlim(0,125)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.spines['left'].set_visible(False)
        style_axes(ax,'x')
        panel_label(ax,letter,title)
        ax.text(0,-.19,f"Balanced: {reference.energy_kwh:,.0f} kWh · {reference.service_person_c_h/1000:.1f}k person·°C·h",
                transform=ax.transAxes,fontsize=8.1,color=COLORS['muted'])
    fig.legend(handles=[Patch(facecolor=COLORS['B'],label='Useful cooling'),Patch(facecolor=COLORS['A'],label='Electricity')],
               loc='upper left',bbox_to_anchor=(.195,.855),ncol=2)
    finish_figure(fig,'How decision priorities change the selected policy',
                  'Outcomes relative to the balanced choice in each venue')
    fig.supxlabel('Outcome relative to balanced choice (%)',y=.043,fontsize=9.5)
    save_figure(fig,Path(figures)/'q4_preference_sensitivity.png')
    plt.close(fig)


def heat_sensitivity(out,figures):
    table=pd.read_csv(Path(out)/'q4_hot_replay.csv')
    table=table.loc[table.season_recommended & table.scenario_id.isin(['base','heat_plus2'])]
    fig,axes=plt.subplots(2,2,figsize=(9.1,6.1),gridspec_kw={'height_ratios':[1.35,1]})
    fig.subplots_adjust(left=.09,right=.97,bottom=.18,top=.81,hspace=.55,wspace=.25)
    maximum=float(table.window_mean_useful_drop_c.max())*1.25
    for column,(venue,title) in enumerate(VENUES):
        group=table.loc[table.venue_id.eq(venue)].set_index('scenario_id').loc[['base','heat_plus2']]
        upper=axes[0,column]; lower=axes[1,column]
        values=group.window_mean_useful_drop_c.to_numpy(dtype=float)
        bars=upper.bar([0,1],values,width=.48,color=[COLORS['A'],COLORS['C']],zorder=3)
        upper.bar_label(bars,labels=[f'{v:.2f}°C' for v in values],padding=5,fontsize=9,fontweight='semibold',color=COLORS['ink'])
        upper.set_xticks([0,1],['Baseline','+2°C'])
        upper.set_ylim(0,maximum)
        upper.set_ylabel('Mean useful SET reduction (°C)' if column==0 else '')
        upper.yaxis.set_major_locator(MaxNLocator(4))
        style_axes(upper)
        panel_label(upper,chr(ord('a')+column),title)
        left=np.zeros(2)
        for field,color,label in [('window_target_met_person_hours',COLORS['B'],'At comfort target'),
                                 ('window_unmet_target_person_hours',COLORS['C'],'Above target'),
                                 ('window_unknown_person_hours',COLORS['unknown'],'Unevaluable')]:
            fraction=100*group[field].to_numpy(dtype=float)/group.window_total_person_hours.to_numpy(dtype=float)
            lower.barh([0,1],fraction,left=left,height=.47,color=color,label=label)
            for y,(start,width) in enumerate(zip(left,fraction)):
                if width>=12:
                    lower.text(start+width/2,y,f'{width:.0f}%',ha='center',va='center',color='white' if color!=COLORS['C'] else COLORS['ink'],fontsize=8.5,fontweight='semibold')
            left+=fraction
        lower.set_yticks([0,1],['Baseline','+2°C'])
        lower.set_ylim(1.55,-.55)
        lower.set_xlim(0,100)
        lower.set_xticks([0,25,50,75,100])
        lower.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        lower.tick_params(axis='y',length=0,pad=7)
        lower.set_xlabel('Share of all visitor time')
        lower.spines['left'].set_visible(False)
        style_axes(lower,'x')
        panel_label(lower,chr(ord('c')+column),'Comfort evidence during the hot window')
    fig.legend(handles=[Patch(facecolor=COLORS['B'],label='At modeled target'),Patch(facecolor=COLORS['C'],label='Above target'),
                        Patch(facecolor=COLORS['unknown'],label='Unevaluable')],loc='lower left',bbox_to_anchor=(.08,.063),ncol=3)
    finish_figure(fig,'Performance under an additional 2°C of heat',
                  'Same season-selected policy · fixed outdoor humidity ratio · matched evaluation support')
    fig.text(.09,.023,'Scenario stress test, not a forecast. Unevaluable exposure is not counted as comfortable.',
             fontsize=8,color=COLORS['muted'])
    save_figure(fig,Path(figures)/'q4_heat_sensitivity.png')
    plt.close(fig)


def make_sensitivity_figures(out,figures):
    apply_style()
    for function in (station_sensitivity,cost_sensitivity,preference_sensitivity,heat_sensitivity):
        function(out,figures)


LEGACY_MAPPING={
    'comparison':'q3_compare', 'pareto_frontier':'q4_tradeoff',
    'epsilon_tradeoff':'q4_pareto_curve', 'sensitivity':'q2b_sensitivity',
    'cost_sensitivity':'q4_cost_sensitivity', 'sensitivity1':'q4_preference_sensitivity',
    'sensitivity2':'q4_heat_sensitivity',
}


def copy_legacy_figures(figures,legacy):
    """Keep every existing root figure name current, with both export formats."""
    figures,legacy=Path(figures),Path(legacy)
    legacy.mkdir(parents=True,exist_ok=True)
    for old,current in LEGACY_MAPPING.items():
        for suffix in ('.png','.svg'):
            source=figures/(current+suffix)
            if source.is_file():
                copy2(source,legacy/(old+suffix))
