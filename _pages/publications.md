---
layout: page
permalink: /publications/
title: publications
description: <span class='star'>*</span> denotes equal contribution
years: [2026, 2025, 2024, 2023, 2022, 2021, 2020, 2019, 2018, 2017, 2016, 2015, 2014, 2013, 2012]
nav: true
nav_order: 1
---
<!-- _pages/publications.md -->

An up-to-date list is available on [Google Scholar](https://scholar.google.com/citations?user=x91u618AAAAJ).

<div class="pub-controls" role="search" aria-label="Filter publications">
  <div class="pub-search-wrap">
    <i class="fas fa-search pub-search-icon" aria-hidden="true"></i>
    <input
      type="search"
      id="pub-search-input"
      class="pub-search-input"
      placeholder="Search by title, author, venue, or year... (press /)"
      aria-label="Search publications"
      autocomplete="off"
    />
    <button
      type="button"
      id="pub-search-clear"
      class="pub-search-clear"
      title="Clear search"
      aria-label="Clear search"
      hidden
    >&times;</button>
  </div>

  <div class="pub-filter-row">
    <div class="pub-year-pills" role="group" aria-label="Filter by year">
      <button type="button" class="pub-year-pill active" data-year="all" aria-pressed="true">All</button>
      {%- for y in page.years %}
      <button type="button" class="pub-year-pill" data-year="{{y}}" aria-pressed="false">{{y}}</button>
      {%- endfor %}
    </div>
    <span id="pub-result-count" class="pub-result-count" aria-live="polite"></span>
  </div>
</div>

<div id="pub-empty-state" class="pub-empty-state" hidden>
  <p>No publications matched your filter.</p>
  <button type="button" id="pub-empty-reset" class="pub-reset-btn">Clear filters</button>
</div>

<div class="publications">

{%- for y in page.years %}
  <h2 class="year">{{y}}</h2>
  {% bibliography -f papers -q @*[year={{y}}]* %}
{% endfor %}

</div>

<script defer src="{{ '/assets/js/publications_search.js' | relative_url }}"></script>
