import re
from collections import Counter, defaultdict
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import SnowballStemmer
from textblob import TextBlob

stemmer=SnowballStemmer('english')
STOP=set(ENGLISH_STOP_WORDS)|set('game games gaming item items thing things got get going really just like time lot day days week weeks one two first store stores order orders ordered local option experience best buy target walmart amazon gamestop gs bb ve ll don didn hasn isn does did had ive im'.split())
def tokens(t):
 return [w for w in re.findall(r'[a-z]+',t.lower().replace('pre-order','preorder').replace('pre order','preorder')) if len(w)>2 and w not in STOP]

def analyze(df,n=10,min_mentions=3):
 df=df.copy().dropna(subset=['competitor','text']); df['competitor']=df.competitor.astype(str).str.strip(); df['text']=df.text.astype(str).str.strip(); df=df[(df.competitor!='')&(df.text!='')].drop_duplicates(['competitor','text']).reset_index(drop=True)
 # Generic sentiment analysis, applied at sentence level, not company level.
 rows=[]; variants=defaultdict(Counter); docs=defaultdict(set)
 for i,r in df.iterrows():
  for sentence in re.split(r'(?<=[.!?])\s+',r.text):
   words=tokens(sentence); stems={stemmer.stem(w) for w in words}
   for w in words: variants[stemmer.stem(w)][w]+=1
   for s in stems: docs[s].add(i)
   rows.append((i,r.competitor,sentence,stems,TextBlob(sentence).sentiment.polarity,r.get('source','')))
 candidates=[]
 for s,ids in docs.items():
  cov=len(set(df.loc[list(ids),'competitor']))
  if len(ids)>=min_mentions and cov>=2:
   candidates.append((s,cov,len(ids)))
 candidates.sort(key=lambda x:(-x[1],-x[2],x[0]))
 chosen=[]
 for s,c,m in candidates:
  if any(len(docs[s]&docs[k])/len(docs[s]|docs[k])>.72 for k in chosen): continue
  chosen.append(s)
  if len(chosen)>=n: break
 evidence=[]; summary=[]
 for s in chosen:
  name=variants[s].most_common(1)[0][0]
  for i,company,sentence,stems,p,source in rows:
   if s in stems: evidence.append(dict(attribute=name,competitor=company,excerpt=sentence,polarity=p,source=source,record=i))
 ev=pd.DataFrame(evidence,columns=['attribute','competitor','excerpt','polarity','source','record'])
 if ev.empty: return df,ev,pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
 # Average sentences within each record, then weight each record equally.
 per=ev.groupby(['attribute','competitor','record'],sort=False).polarity.mean().reset_index()
 for a in ev.attribute.unique():
  for c in df.competitor.unique():
   vals=per[(per.attribute==a)&(per.competitor==c)].polarity
   summary.append(dict(attribute=a,competitor=c,mentions=len(vals),score=round(3+2*vals.mean(),2) if len(vals) else float('nan')))
 result=pd.DataFrame(summary); scores=result.pivot(index='attribute',columns='competitor',values='score').reindex(ev.attribute.unique()); counts=result.pivot(index='attribute',columns='competitor',values='mentions').reindex(scores.index)
 return df,ev,result,scores,counts

def findings(scores,counts):
 out=[]
 for a in scores.index:
  v=scores.loc[a].dropna(); coverage=len(v); total=len(scores.columns)
  if coverage==total and v.max()-v.min()<=.6: out.append((a,'Similar performance',f'All {total} retailers represented; score spread {v.max()-v.min():.2f}.'))
  if coverage==total and v.max()<3: out.append((a,'Potential gap',f'All {total} score below neutral; highest {v.max():.2f}.'))
  elif coverage>=3 and v.max()<3: out.append((a,'Partial-coverage gap',f'{coverage}/{total} retailers score below neutral; missing retailers prevent a market-wide conclusion.'))
 return out
