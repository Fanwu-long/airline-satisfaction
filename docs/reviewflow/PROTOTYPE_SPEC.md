# ReviewFlow 0.1 prototype contract

Status: prototype branch `prototype/reviewflow-intent-routing`. The published v2.0.0 research release on `main` is unchanged until this branch is reviewed.
Purpose: model-agnostic multiclass routing with a finite per-batch human-review budget,
persistent approve/correct/unable feedback, pending backlog and an auditable export.
Not a banking decision tool: the example recognises customer-message intents, not credit,
fraud, urgency, actual support departments or autonomous money movement.

## Product workflow

1. Import CSV/JSON model scores, or texts scored by one explicitly configured trusted local
   BANKING77 adapter. Model artifacts are never uploaded through the browser.
2. Validate the complete batch. Missing/invalid probability rows cause rejection, not guessed labels.
3. Freeze model version, class vocabulary and routing policy for the batch. A uniquely highest
   class at/above threshold is eligible for machine routing; exact top ties need review.
4. Optional deterministic random audit of eligible machine cases also consumes review capacity.
   Route uncertain/audit candidates by confidence ascending then record id. First K are queued;
   overflow remains pending. Never force automatic routing because staff capacity is exhausted.
5. Human reviewers approve the suggestion, correct to another allowed intent, or mark unable.
   Keep original prediction unchanged, separate final source, reviewer, timestamp and revision.
6. Export decisions and audit events. Reviewer decisions are not independent ground truth;
   agreement on a selected review queue is not unbiased model accuracy.

## Python module scopes and contracts

### reviewflow.engine

- Policy dataclass: confidence_threshold:float=.85, review_capacity:int=20,
  audit_fraction:float=0, audit_seed:int=42, policy_version:str='manual-v1'.
- plan_batch(labels:list[str], records:list[dict], policy:Policy)->list[dict].
  Each input record: id:str, text:str(optional default empty), scores:dict[label,float].
  Validate 2..500 unique nonempty labels, 1..10000 records, id1..200 chars unique,
  text length<=20000 chars, all scores finite in[0,1], exact vocabulary, sum within1e-6
  of1. No missing score imputation/renormalisation. Copy input; stable deterministic outputs.
- Output item: id,text,scores,predicted_label,confidence,margin,status,routing_reason,
  final_label,decision_source,audit_selected,review_rank,revision=0.
  status one of auto_routed,review_queued,pending; final_label only auto_routed;
  decision_source='model' for auto, otherwise None. routing_reason='confidence',
  'uncertain','ambiguous_top_tie','random_audit'. review_rank integer1..candidate_count
  for review candidates; None otherwise. Pending retains suggestion but no final label.

### reviewflow.store

SQLiteStore(path:Path), init creates schema in local ignored state.
- create_batch(name:str,labels:list[str],model:dict,policy:dict,planned:list[dict])->dict batch.
  root API validates/engine plans first; store must enforce allowed states and ids/labels.
- list_batches()->list[dict]; get_batch(batch_id)->dict; list_items(batch_id,*,status=None,
  query='',limit=200,offset=0)->dict {'items':list,'total':int}; get_item(batch_id,item_id)->dict.
- review(batch_id,item_id,*,action:'approve'|'correct'|'unable',label:str|None,
  reviewer:str,notes:str='',expected_revision:int)->dict updated item.
  Only review_queued can be reviewed. Approve uses original predicted label; correct requires
  valid vocabulary; unable produces status='unable' and no final_label. Reviewed status='reviewed',
  decision_source='human', revision+1; unable decision_source='human', no final decision.
  Stale revision or already processed raises ConflictError; missing raises NotFoundError;
  invalid action/label raises ValueError. Transaction protects state+event update atomically.
- add_capacity(batch_id,*,additional:int,actor:str,expected_revision:int)->dict batch.
  Explicitly increases total allocated per-batch budget and promotes pending in stored rank order;
  previously reviewed/unable still consumed a slot. No silent recycling; batch.revision increments.
- events(batch_id)->list[dict], ordered append-only application-level history.
- export_rows(batch_id)->list[dict] (raw local rows, API handles CSV escaping).
- stats(batch_id)->dict: counts by status, records_total, auto_count, human_final_count,
  queued_count,pending_count,unable_count,completed_count,model_human_agreement,reviewed_count,
  corrected_count, review_capacity, used_review_slots.
  agreement only on reviewed items, None if none; do not call it accuracy.
Batch dict fields: id,name,created_at,labels,model,policy,revision,records_total.
Each item additionally reviewer,notes,reviewed_at (None before review).
Events contain id/seq,batch_id,item_id(optional),event,actor,created_at,payload.
The SQLite file can be edited by its owner; application append-only is not tamper-proof proof.

### reviewflow.text_model

TextModel.load(path:Path)->TextModel from trusted explicitly configured local artifact dir.
.load verifies manifest/files/versions; pickle/joblib is trusted-only, no UI model upload.
.labels:list[str], .metadata:dict, .score(texts:list[str])->list[dict[label,float]].
TFIDF(word1–2 + character3–5) + LogisticRegression baseline; optional stronger methods later.
Fitted text vocab/preprocessing never sees validation/calibration/policy/test rows.
Calibration fit and threshold selection use separate designated dev partitions.
Model metadata has id/version/training scope/label vocabulary/dataset hashes/runtime/limitations.
Official BANKING77 test split is used only after development choices freeze. No test text output
committed; public artifacts are aggregates and hand-written examples only. Dataset CC-BY4.0.
No expert labels, dates or operational costs: no learning-to-defer/human performance claim.

## Local HTTP API contract (root integrates)

create_app(db_path:Path, model_dir:Path|None=None)->FastAPI, optional local-only upload_token.
- GET /api/health -> {'status':'ok','version':'0.1.0','mode':'local_prototype'}
- GET /api/meta -> {'model_available':bool,'model':dict|None,'labels':list,
  'max_records':10000,'model_limitations':list,'notice':str}
- GET /api/demo -> {'name':str,'labels':list,'records':list,'model':dict,
  'policy':{'confidence_threshold':.85,'review_capacity':2,'audit_fraction':0,'audit_seed':42,'policy_version':'demo-v1'}}.
  Demo is explicitly fictional model scores; not trained-model evidence.
- POST /api/batches -> body {'name':str,'labels':list,'model':dict,'records':list,
  'policy':{...}}, returns batch. Generic scores import never substitutes trained score evidence.
- POST /api/batches/text -> {'name':str,'records':[{'id':str,'text':str}], 'policy':{...}},
  requires configured local TextModel; returns batch.
- POST /api/batches/csv -> multipart file, name, policy_json; columns id,text and score::<label>
  for score mode (exact class vocabulary inferred), or id,text for trained-model mode.
  Input<=5MB, UTF8, strict IDs/content; no model paths accepted.
- GET /api/batches -> list; GET /api/batches/{id} -> batch; GET .../{id}/items?status=&query=&limit=&offset= -> dict.
- GET .../{id}/stats -> stats; GET .../{id}/events -> list.
- POST .../{id}/items/{item_id}/review -> {'action':str,'label':str|None,'reviewer':str,'notes':str,'expected_revision':int}; returns item.
- POST .../{id}/capacity -> {'additional':int,'actor':str,'expected_revision':int}; returns batch.
- GET .../{id}/export.csv -> download CSV; GET .../{id}/events.json -> audit export.
- GET / serves static local UI. No CDN/dependency/CDN fonts, no cross-origin fetch, no eval/innerHTML for user content.
  UI renders with textContent. Server binds127.0.0.1 by CLI. No authentication/enterprise
  access control claim. Require same-origin for writes; no permissive CORS.

## UI scope

Light, restrained desktop/mobile workflow: introduction + import controls/demo button,
batch selector/stats, searchable status-filtered table, review panel with predicted and top3
scores, approve/correct/unable, named reviewer/notes, explicit capacity increment, events and
CSV audit downloads. All display data from actual endpoints. Clear trained model / fictional
score demo provenance. No fake production throughput or claimed financial returns.

## Acceptance

- Generic two-class and77-class scores work without airline fields. Invalid batch is atomic.
- Capacity0, exact ties, duplicate IDs, stale reviews, repeated review, pending overflow,
  unable and explicit capacity increment are tested. Restart keeps state/history.
- Real browser demonstrates import -> queue -> correct -> approve -> pending promotion ->
  export, with no JS error, unsafe HTML interpretation or mobile page overflow.
- Offline benchmark reports all-auto and validation-selected threshold, random and fixed-budget
  review diagnostics. Test-truth oracle review is clearly hypothetical and not mixed with
  real user review. No SLA/cost/business savings without independently collected human evidence.
