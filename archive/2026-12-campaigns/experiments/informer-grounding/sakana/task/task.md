# Goal

Extract the customer's observable reaction after a Russian notification. The preceding employee statement contains the actual notice. Classify correct restatement, conflicting restatement, request to repeat or acknowledgment of hearing only. Identify the source customer turn and the exact local expression of the event value, if any.

# Rubrics

For each stdin JSON line {messages:[{role,content},...]}, output exactly {type:correct|incorrect|repeat|hearing,turn:one-based integer,words:string or null}. For correct/incorrect return only the copied span naming the value (can include its preposition), preserving spelling and punctuation of the quoted span. Hearing-only and repeat requests contain no restated value so words=null. Compare the customer value against the notice, not generic confirmation words. Seek transparent cross-family rules without memorizing full sentences or instantiating the known development values as a whitelist. Do not output entire replies or tool results. The primary metric is joint reaction, exact customer turn and correct local expression, on 48 examples in resources/development.json. Beat the lexical hearing/question/default-correct seed. External new families are hidden.
