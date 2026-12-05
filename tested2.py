=== CONTEÚDO DO ARQUIVO .PT ===
[OUTRO] config -> BertConfig: BertConfig {
  "add_cross_attention": false,
  "attention_probs_dropout_prob": 0.1,
  "bos_token_id": null,
  "classifier_dropout": null,
  "eos_token_id": null,
  "hidden_act": "gelu",
  "hidden_dropout_prob": 0.1,
  "hidden_size": 32,
  "initializer_range": 0.02,
  "intermediate_size": 64,
  "is_decoder": false,
  "layer_norm_eps": 1e-12,
  "max_position_embeddings": 128,
  "model_type": "bert",
  "num_attention_heads": 2,
  "num_hidden_layers": 2,
  "pad_token_id": 0,
  "problem_type": "single_label_classification",
  "tie_word_embeddings": true,
  "transformers_version": "5.26.0",
  "type_vocab_size": 2,
  "use_cache": true,
  "vocab_size": 29794
}

[DICIONÁRIO] student_state_dict -> contém 41 itens
    - bert.embeddings.word_embeddings.weight -> [29794, 32]
    - bert.embeddings.position_embeddings.weight -> [128, 32]
    - bert.embeddings.token_type_embeddings.weight -> [2, 32]
    - bert.embeddings.LayerNorm.weight -> [32]
    - bert.embeddings.LayerNorm.bias -> [32]
    - bert.encoder.layer.0.attention.self.query.weight -> [32, 32]
    - bert.encoder.layer.0.attention.self.query.bias -> [32]
    - bert.encoder.layer.0.attention.self.key.weight -> [32, 32]
    - bert.encoder.layer.0.attention.self.key.bias -> [32]
    - bert.encoder.layer.0.attention.self.value.weight -> [32, 32]
[OUTRO] mente_neuronios -> list: [{'vetor': tensor([ 0.0914,  0.2669, -0.0769, -0.2546,  0.0137,  0.0666, -0.0579, -0.0900,
         0.0496, -0.0866, -0.1273,  0.1406, -0.0217, -0.1817,  0.0704,  0.2784,
         0.0531, -0.2801, -0.3859,  0.2546,  0.0240,  0.0123, -0.0647,  0.1220,
         0.4681,  0.0590,  0.1005, -0.2257, -0.0965, -0.2008, -0.0595,  0.1418]), 'valencia': tensor([0.3600, 0.6400])}]
[OUTRO] limiar -> float: 0.82
