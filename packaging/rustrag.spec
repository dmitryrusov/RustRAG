Name:           rustrag
Version:        %{lr_version}
Release:        1%{?dist}
Summary:        RustRAG text core in Safe Rust
License:        MIT and CC-BY-SA-3.0
Source0:        rustrag

%description
Chunking, tokenizing and sentence segmentation, with BM25, citation checks,
file/PostgreSQL workspace storage, optional Qdrant vectors and a Neo4j graph,
a REST API with the bundled WebUI, and migration from supported source stores
and GraphRAG.
One CLI binary with subcommands: index, query, serve, workspace, migrate,
dict, chunk, jobs, tokenize, segment, normalize, bench.

%install
install -d %{buildroot}%{_bindir} %{buildroot}%{_datadir}/rustrag
install -m 0755 %{_sourcedir}/rustrag %{buildroot}%{_bindir}/rustrag
install -m 0644 %{_sourcedir}/ru.lrdict.gz %{buildroot}%{_datadir}/rustrag/ru.lrdict.gz
install -m 0644 %{_sourcedir}/ru_context.tsv.gz %{buildroot}%{_datadir}/rustrag/ru_context.tsv.gz
install -m 0644 %{_sourcedir}/ru_context_perceptron.tsv.gz \
    %{buildroot}%{_datadir}/rustrag/ru_context_perceptron.tsv.gz
install -m 0644 %{_sourcedir}/data-README.md %{buildroot}%{_datadir}/rustrag/README.md

%files
%{_bindir}/rustrag
%{_datadir}/rustrag/ru.lrdict.gz
%{_datadir}/rustrag/ru_context.tsv.gz
%{_datadir}/rustrag/ru_context_perceptron.tsv.gz
%{_datadir}/rustrag/README.md

%changelog
* Mon Nov 30 2026 rusovda <rusovda@gmail.com> - %{lr_version}-1
- Current release: retrieval, PostgreSQL/Qdrant/Neo4j stores, REST API,
  WebUI, migration, dictionary morphology and citation checks.
* Sun Nov 29 2026 rusovda <rusovda@gmail.com> - 0.1.0-1
- Initial package: text core (F/R chunkers, tokenizer, sentence segmentation).
