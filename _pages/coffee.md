---
layout: coffee-index
permalink: /coffee/
title: coffee
nav: true
nav_order: 4
description: I usually brew with a V60. Here’s what I’ve been drinking.
---

{% assign entries = site.brews | sort: 'date' | reverse %}

<div class="brew-list">
  {% for entry in entries %}
    <a class="brew-link" href="{{ entry.url | relative_url }}">
      {% if entry.package_image %}
        <img src="{{ entry.package_image | relative_url }}" alt="" loading="lazy">
      {% endif %}
      <span class="brew-summary">
        <time datetime="{{ entry.date | date: '%F' }}">{{ entry.date | date: '%-d %B %Y' }}</time>
        <strong>{{ entry.title | escape }}</strong>
        <span>{{ entry.roaster | escape }}{% if entry.process %} · {{ entry.process | escape }}{% endif %}</span>
        {% if entry.summary %}<span class="brew-excerpt">{{ entry.summary | escape }}</span>{% endif %}
      </span>
      <span class="brew-end">
        {% if entry.rating %}<span aria-label="Enjoyment {{ entry.rating }} out of 5">{{ entry.rating }} <small>/ 5</small></span>{% endif %}
        <span aria-hidden="true">→</span>
      </span>
    </a>
  {% endfor %}
</div>
