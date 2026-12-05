import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from engine import analyze,findings,GUIDE
import json, re
st.set_page_config(page_title='Blue Ocean Attribute Extractor',layout='wide')
st.title('Blue Ocean Attribute Extractor')
st.caption('Customer-language strategy canvas | Physical video game retail')
base=Path(__file__).parent
mode=st.radio('Data source',['Preloaded gaming customer comments','Upload CSV','Paste CSV'],horizontal=True)
if mode=='Preloaded gaming customer comments': df=pd.read_csv(base/'reviews.csv')
elif mode=='Upload CSV':
 f=st.file_uploader('CSV with competitor, text, source columns',type='csv')
 if not f: st.stop()
 df=pd.read_csv(f)
else:
 import io
 raw=st.text_area('Paste CSV with competitor,text,source header',height=150)
 if not raw: st.stop()
 df=pd.read_csv(io.StringIO(raw))
if not {'competitor','text'}.issubset(df.columns): st.error('Required columns: competitor, text. Optional: source.');st.stop()
st.write('Each row is a customer-language excerpt; multiple excerpts can originate from the same comment. Cross-retailer comments are assigned to each retailer mentioned.')
st.dataframe(df.groupby('competitor').size().rename('Excerpts'),use_container_width=True)
with st.expander('Inspect or download input evidence'):
 st.dataframe(df,use_container_width=True); st.download_button('Download input CSV',df.to_csv(index=False),'reviews.csv')
with st.expander('Inspect or edit the evidence-derived theme coding guide'):
 st.write('The initial guide was developed inductively by grouping recurring phrases in the supplied gaming comments. It is not unsupervised topic discovery. Edit the themes and matching expressions for a different corpus; only themes meeting the evidence thresholds are retained.')
 raw_guide=st.text_area('Theme names and matching regular expressions (JSON)',json.dumps(GUIDE,indent=2),height=330)
try:
 guide=json.loads(raw_guide)
 if not isinstance(guide,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in guide.items()): raise ValueError('Expected theme names and regex strings')
 for pattern in guide.values(): re.compile(pattern)
except (ValueError,re.error) as ex:
 st.error(str(ex));st.stop()
n=st.slider('Maximum extracted attributes',7,20,12); minimum=st.slider('Minimum mentions across dataset',2,10,3)
if st.button('Generate Strategy Canvas',type='primary') or mode=='Preloaded gaming customer comments':
 clean,ev,result,scores,counts=analyze(df,n,minimum,guide)
 if scores.empty: st.warning('Insufficient recurring terms. Add more excerpts or reduce minimum mentions.');st.stop()
 st.subheader('Extracted attributes and supporting evidence')
 st.write('Recurring customer phrases are matched to the editable, corpus-derived coding guide. Themes are retained only when they occur in at least two retailers and meet the minimum excerpt count. Ranked by retailer coverage, then excerpt count. This is assisted qualitative coding, not fully automatic discovery.')
 for a in scores.index:
  with st.expander(f'{a} — {int(counts.loc[a].sum())} excerpt mentions'):
   st.dataframe(ev[ev.attribute==a][['competitor','matched','excerpt','polarity','method','source']],use_container_width=True)
 st.subheader('Scoring method')
 st.markdown('Positive or negative experience cues receive +1 or −1; conflicting cues receive 0. If neither cue appears, TextBlob sentence polarity is used. For each theme, average matching sentence polarities within each excerpt, then average across excerpts for that retailer. **Score = 3 + 2 × mean polarity**. A score of 3 is neutral; missing evidence is blank, not zero. Counts are excerpts, not unique customers. Sentiment is a sentence-level proxy, not a validated attribute-specific rating.')
 st.dataframe(scores.style.format('{:.2f}',na_rep='—'),use_container_width=True)
 st.caption('Evidence counts'); st.dataframe(counts,use_container_width=True)
 st.subheader('Strategy Canvas')
 fig,ax=plt.subplots(figsize=(12,5));
 for c in scores.columns: ax.plot(range(len(scores)),scores[c],marker='o',label=c)
 ax.set_xticks(range(len(scores)),scores.index,rotation=35,ha='right');ax.set_ylim(1,5);ax.set_ylabel('Sentiment score (1–5)');ax.axhline(3,color='gray',ls='--',lw=.7);ax.legend(ncol=3);ax.grid(alpha=.2);fig.tight_layout();st.pyplot(fig)
 st.subheader('Potential openings')
 f=findings(scores,counts)
 for a,t,detail in f: st.write(f'**{t}: {a}.** {detail}')
 if not f: st.write('No attributes meet the stated thresholds. Collect more evidence rather than force a conclusion.')
 st.caption('Similar performance: all retailers observed and score range ≤0.6. Sample-wide gap: all retailers observed and highest score <3. Broad weakness: all observed, at least all but one below 3 and mean below 3. Partial gap: at least three observed and all below 3. These are exploratory thresholds, not statistical tests.')
 if 'GameStop' in scores.columns:
  candidates=[a for a,t,d in f if t in ('Sample-wide gap','Broad weakness','Partial-coverage gap') and pd.notna(scores.loc[a,'GameStop'])]
  if candidates:
   a=min(candidates,key=lambda x:scores.loc[x,'GameStop']); st.write(f'Recommendation: investigate {a.lower()} for GameStop (score {scores.loc[a,"GameStop"]:.2f}). Review the underlying excerpts and test a targeted improvement before investing. This is a hypothesis, not proof of demand or profitability.')
  else: st.write('Recommendation: gather more evidence before proposing a market-gap investment.')
 st.warning('Convenience sample from gaming forums, often collector-specific and event-driven; selection bias, repeated contributors, sarcasm and short excerpts limit inference. Scores do not measure market share or willingness to pay.')
 st.download_button('Download scores',scores.to_csv(),'scores.csv');st.download_button('Download evidence',ev.to_csv(index=False),'evidence.csv')
