"""SYNTHETIC TEST DOUBLE. Never publish its output as model evidence."""
class FakeModel:
    synthetic = True
    model_id = 'FAKE-CANNED-TEST-ONLY'
    revision = 'synthetic-fixture-v1'
    quantisation = 'not-a-model'
    metadata = {'provenance':'synthetic-test-double','gpu':'not used'}
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []
    def __call__(self, image, prompt):
        self.calls.append((image.size,prompt))
        item = next(self.outputs)
        if isinstance(item, Exception):
            raise item
        return {'raw_text':item,'token_conf':None,'new_tokens':None}
