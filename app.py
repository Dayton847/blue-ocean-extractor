import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from engine import analyze,findings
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
n=st.slider('Maximum extracted attributes',7,20,12); minimum=st.slider('Minimum mentions across dataset',2,10,3)
if st.button('Generate Strategy Canvas',type='primary') or mode=='Preloaded gaming customer comments':
 clean,ev,result,scores,counts=analyze(df,n,minimum)
 if scores.empty: st.warning('Insufficient recurring terms. Add more excerpts or reduce minimum mentions.');st.stop()
 st.subheader('Extracted attributes and supporting evidence')
 st.write('Terms are extracted using stemming and frequency across retailers; no preset attribute list. These are lexical proxies, not validated semantic themes.')
 for a in scores.index:
  with st.expander(f'{a} — {int(counts.loc[a].sum())} excerpt mentions'):
   st.dataframe(ev[ev.attribute==a][['competitor','excerpt','polarity','source']],use_container_width=True)
 st.subheader('Scoring method')
 st.markdown('TextBlob sentence polarity ranges from −1 to +1. For each term, average matching sentence polarities within each excerpt, then average across excerpts for that retailer. **Score = 3 + 2 × mean polarity**. A score of 3 is neutral; missing evidence is blank, not zero. Counts are excerpts, not unique customers. Sentiment is a sentence-level proxy, not a validated attribute-specific rating.')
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
 st.caption('Similar performance: all retailers observed and score range ≤0.6. Potential gap: all retailers observed and highest score <3. Partial gap: at least three observed and all below 3; not a market-wide finding.')
 st.write('Recommendation: investigate low-scoring recurring customer experiences using the underlying comments. For GameStop, test reliable fulfillment and protective packaging with a pilot before committing to investment. This is a hypothesis, not proof of demand or profitability.')
 st.warning('Convenience sample from gaming forums, often collector-specific and event-driven; selection bias, repeated contributors, sarcasm and short excerpts limit inference. Scores do not measure market share or willingness to pay.')
 st.download_button('Download scores',scores.to_csv(),'scores.csv');st.download_button('Download evidence',ev.to_csv(index=False),'evidence.csv')
