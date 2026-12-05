import re
import pandas as pd
from textblob import TextBlob
# Inductive coding guide: phrases grouped after inspecting the supplied customer corpus.
# No scores or final attribute rankings are preset. Users can edit the guide in the app.
GUIDE = {
 'Delivery timeliness': r'release day|day one|day early|on time|delay\w*|week\w* to arrive|waited up to|until monday|till monday|shipping by|shipping on|tracking info|stuck in|preparing to ship|days after release|night before',
 'Preorder fulfillment': r'pre\s*[- ]?order\w*|cancel\w*|failed me|unreliable|no confidence|honour|not quite ready',
 'Product condition': r'damag\w*|squash\w*|crush\w*|dent\w*|scrap\w*|smash\w*|perfect condition|good condition|intact|indentation|opened|torn|sealed|bent|sticker\w*',
 'Protective packaging': r'packag\w*|well packed|bubble\s*(?:mailer|pack|protectors|wrap)|paper bag|plastic bag|padded envelope\w*|packing|shipping protection|cardboard box|boxes filled',
 'Returns and replacements': r'\breturn\w*|replacement\w*|refund\w*|exchange\w*',
 'Price and savings': r'\d+%|\$\d+|\d+\$|shipping cost\w*|free shipping|shipping is free|half off|rewards|prices|paid \$|shipping threshold',
 'Pickup convenience': r'pick\s*[- ]?up|in.store|local store|minutes away|drive \d|midnight release',
 'Stock availability': r'in stock|out of stock|lack of stock|sold out|never have|had so many|copies available|had something in stock|had none|no replacements',
 'Checkout experience': r'checkout|error message\w*|in line|kicks me out|let me through',
 'Customer service': r'customer support|customer service|contacted|human customer service agent',
}
# Explicit, inspectable experience cues supplement generic sentiment, which often misses factual complaints.
NEG = r'failed|unreliable|cancel(?:ed|led|ation|lation)|damag(?:ed|e)|squashed|crushed|dented|scrapes|smashed|torn|flimsy|unhappy|lack of|never have|ran out|sold out|delayed|stuck in|error messages|kicks me out|too much to justify|no tracking|no confidence|not quite ready|hardly ever|don.t always|till monday|waited up to|not a single bit|worst|stolen|frustrating|no bubble wrap|no replacements|had none'
POS = r'perfect condition|good condition|well packed|well packaged|amazing in packaging|low friction|day early|on release day|no issues|hasn.t failed|copies available|free shipping|shipping is free|best replacement|arrived safely|nicely|let me through|rewards|5% off|save that 5%'
def polarity(s):
 s=s.lower(); p=bool(re.search(POS,s)); s=re.sub(r'hasn.t failed|no issues','',s); n=bool(re.search(NEG,s));
 if p and n: return 0.0,'mixed cues'
 if p: return 1.0,'positive cue'
 if n: return -1.0,'negative cue'
 return float(TextBlob(s).sentiment.polarity),'TextBlob fallback'
def analyze(df,n=10,min_mentions=3,guide=None):
 guide=GUIDE if guide is None else guide
 df=df.copy().dropna(subset=['competitor','text']); df['competitor']=df.competitor.astype(str).str.strip();df['text']=df.text.astype(str).str.strip();df=df[(df.competitor!='')&(df.text!='')].drop_duplicates(['competitor','text']).reset_index(drop=True)
 evidence=[]
 for a,pattern in guide.items():
  for i,r in df.iterrows():
   for s in re.split(r'(?<=[.!?])\s+|;\s+',r.text):
    matches=re.findall(pattern,s,re.I)
    if matches:
     p,why=polarity(s)
     evidence.append(dict(attribute=a,competitor=r.competitor,excerpt=s,polarity=p,method=why,matched='; '.join(matches),source=r.get('source',''),record=i))
 ev=pd.DataFrame(evidence,columns=['attribute','competitor','excerpt','polarity','method','matched','source','record'])
 if ev.empty: return df,ev,pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
 ranking=ev.groupby('attribute').agg(mentions=('record','nunique'),coverage=('competitor','nunique')).query('mentions >= @min_mentions and coverage >= 2').sort_values(['coverage','mentions'],ascending=False).head(n)
 ev=ev[ev.attribute.isin(ranking.index)]
 per=ev.groupby(['attribute','competitor','record']).polarity.mean().reset_index(); summary=[]
 for a in ranking.index:
  for c in sorted(df.competitor.unique()):
   vals=per[(per.attribute==a)&(per.competitor==c)].polarity
   summary.append(dict(attribute=a,competitor=c,mentions=len(vals),score=round(3+2*vals.mean(),2) if len(vals) else float('nan')))
 result=pd.DataFrame(summary)
 if result.empty:return df,ev,result,pd.DataFrame(),pd.DataFrame()
 scores=result.pivot(index='attribute',columns='competitor',values='score').reindex(ranking.index); counts=result.pivot(index='attribute',columns='competitor',values='mentions').reindex(scores.index)
 return df,ev,result,scores,counts
def findings(scores,counts):
 out=[]
 for a in scores.index:
  v=scores.loc[a].dropna(); coverage=len(v); total=len(scores.columns); low=int((v<3).sum()); spread=v.max()-v.min()
  if coverage==total and spread<=.6: out.append((a,'Similar performance',f'All {total} represented; spread {spread:.2f}.'))
  if coverage==total and v.max()<3: out.append((a,'Sample-wide gap',f'All {total} below neutral; highest {v.max():.2f}.'))
  elif coverage==total and low>=total-1 and v.mean()<3: out.append((a,'Broad weakness',f'{low}/{total} below neutral; mean {v.mean():.2f}. Not a universal gap.'))
  elif coverage>=3 and v.max()<3: out.append((a,'Partial-coverage gap',f'{coverage}/{total} observed and below neutral.'))
 return out
